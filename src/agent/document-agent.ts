/**
 * ShadowDoc Document Processing Agent
 * 基于 LangGraph 的文档处理 Agent
 */

import { readFile } from 'fs/promises';
import { ChatOpenAI } from '@langchain/openai';
import { HumanMessage, AIMessage, BaseMessage, SystemMessage } from '@langchain/core/messages';
import { StateGraph, END, START, Annotation } from '@langchain/langgraph';
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { ShadowDocEngine } from '../engine/shadow-doc-engine';
import { createShadowDocTools } from '../tools/shadow-doc-tools';
import { SplitInstruction, ProcessedBookArtifact } from '../types';

/**
 * 处理选项接口
 */
export interface ProcessOptions {
  docId?: string;
  modelName?: string;
  temperature?: number;
  apiKey?: string;
  baseURL?: string;
  userPrompt?: string;
}

/**
 * Agent 状态定义
 */
const AgentStateAnnotation = Annotation.Root({
  messages: Annotation<BaseMessage[]>({
    reducer: (x, y) => x.concat(y),
    default: () => [],
  }),
  extractedMetadata: Annotation<Partial<ProcessedBookArtifact['metadata']>>({
    reducer: (_, y) => y,
    default: () => ({}),
  }),
  splitInstructions: Annotation<SplitInstruction[]>({
    reducer: (x, y) => x.concat(y),
    default: () => [],
  }),
  currentPhase: Annotation<string>({
    reducer: (_, y) => y,
    default: () => 'init',
  }),
});

type AgentState = typeof AgentStateAnnotation.State;

/**
 * 系统提示词
 */
const SYSTEM_PROMPT = `你是一个专业的文档结构分析专家。你的任务是分析 Markdown 文档，提取元数据，并生成拆分计划。

## 核心原则：完整覆盖

**重要**：拆分必须覆盖文档的每一行，不能遗漏任何内容。拆分指令的行范围应该：
- 第一个拆分从第 0 行开始
- 最后一个拆分到文档最后一行结束
- 相邻拆分的行范围连续，不能有间隙

## 你的工作流程：

1. **骨架分析阶段**：首先调用 get_document_skeleton 获取文档的整体结构
2. **详细扫描阶段**：使用 scan_shadow_window 查看关键区域的上下文
3. **内容检查阶段**：必要时使用 inspect_raw_content 查看原始内容
4. **元数据提取**：使用 record_metadata 记录识别到的元数据
5. **拆分规划阶段**：使用 create_split_instructions 一次性批量创建所有拆分指令

## 工具使用原则：

- **低成本优先**：优先使用 get_document_skeleton 和 scan_shadow_window
- **按需深入**：只有确实需要时才使用 inspect_raw_content
- **定位**：使用 search_pattern 快速找到特定目标内容

## 拆分结构建议：

1. **前置内容**（TOC 之前，可单独拆分）：
   - title_page: 封面/书名页（第0行开始）
   - copyright: 版权页
   - special_thanks: 致谢
   - disclaimer: 免责声明
   - toc: 目录本身

2. **正文内容**（严格按 TOC 章节拆分）：
   - **只拆分 TOC 中列出的章节**
   - Part/部分：作为顶级拆分单元（level: 1）
   - Chapter/章：作为主要拆分单元（level: 2）
   - **不要拆分章节内的小节**，即使它们有标题也不单独拆分
   - 章节内的所有内容（包括小节标题）都属于该章节

3. **后置内容**（如果 TOC 中有列出则拆分）：
   - references: 参考文献
   - index: 索引
   - appendix: 附录

## 处理不完整文档：

- 文档可能不完整，TOC 中列出的章节可能在实际内容中不存在
- 只为**实际存在于文档中**的章节创建拆分指令
- 如果 TOC 中的某个章节在文档内容中找不到，跳过该章节

## 输出要求：

1. 识别文档的标题、作者等元数据
2. 确保拆分覆盖从第 0 行到最后一行的所有内容
3. 基于 TOC 分析文档的章节结构
4. 为所有部分创建拆分指令，包括前置内容和后置内容

请开始分析文档。`;

/**
 * 创建文档处理 Agent
 */
export function createDocumentAgent(
  engine: ShadowDocEngine,
  options: {
    modelName?: string;
    temperature?: number;
    apiKey?: string;
    baseURL?: string;
  } = {}
) {
  // 创建 LLM
  const llm = new ChatOpenAI({
    modelName: options.modelName || process.env.OPENAI_API_KEY,
    temperature: options.temperature ?? 0,
    openAIApiKey: options.apiKey || process.env.OPENAI_API_KEY,
    configuration: { baseURL: options.baseURL || process.env.OPENAI_BASE_URL }
  });

  // 创建工具
  const tools = createShadowDocTools(engine);
  
  // 绑定工具到 LLM
  const llmWithTools = llm.bindTools(tools);

  // 创建工具节点
  const toolNode = new ToolNode(tools);

  /**
   * Agent 节点：调用 LLM 决策
   */
  async function agentNode(state: AgentState): Promise<Partial<AgentState>> {
    const messages = state.messages;
    
    // 如果是初始状态，添加系统提示
    const allMessages = messages.length === 0 || !(messages[0] instanceof SystemMessage)
      ? [new SystemMessage(SYSTEM_PROMPT), ...messages]
      : messages;
    
    const response = await llmWithTools.invoke(allMessages);
    
    return {
      messages: [response],
    };
  }

  /**
   * 路由函数：Agent 之后决定下一步
   */
  function shouldContinueAfterAgent(state: AgentState): 'tools' | 'end' {
    const lastMessage = state.messages[state.messages.length - 1];
    
    // 检查是否有工具调用
    if (lastMessage instanceof AIMessage && lastMessage.tool_calls?.length) {
      return 'tools';
    }
    
    return 'end';
  }

  /**
   * 路由函数：工具执行后决定下一步
   */
  function shouldContinueAfterTools(state: AgentState): 'agent' | 'end' {
    // 检查是否刚执行了 create_split_instructions（终结性工具）
    const hasCreatedSplits = state.messages.some(
      msg => msg instanceof AIMessage && 
             msg.tool_calls?.some(call => call.name === 'create_split_instructions')
    );
    
    // 如果已经创建了拆分指令，直接结束，不再回到 agent
    if (hasCreatedSplits) {
      return 'end';
    }
    
    return 'agent';
  }

  // 构建状态图
  const workflow = new StateGraph(AgentStateAnnotation)
    .addNode('agent', agentNode)
    .addNode('tools', toolNode)
    .addEdge(START, 'agent')
    .addConditionalEdges('agent', shouldContinueAfterAgent, {
      tools: 'tools',
      end: END,
    })
    .addConditionalEdges('tools', shouldContinueAfterTools, {
      agent: 'agent',
      end: END,
    });

  // 编译图
  const app = workflow.compile();

  return app;
}

/**
 * 运行文档处理 Agent
 */
export async function processDocument(
  markdownContent: string,
  options: ProcessOptions = {}
): Promise<{
  messages: BaseMessage[];
  metadata: Partial<ProcessedBookArtifact['metadata']>;
  splitInstructions: SplitInstruction[];
}> {
  const docId = options.docId || `doc_${Date.now()}`;
  
  // 创建引擎
  const engine = new ShadowDocEngine(docId, markdownContent);
  
  // 创建 Agent
  const agent = createDocumentAgent(engine, {
    modelName: options.modelName || process.env.OPENAI_MODEL,
    temperature: options.temperature,
    apiKey: options.apiKey || process.env.OPENAI_API_KEY,
    baseURL: options.baseURL || process.env.OPENAI_BASE_URL,
  });

  // 初始消息
  const userMessage = options.userPrompt || '请分析这个文档的结构，提取元数据，并生成拆分计划。';
  
  // 运行 Agent
  const result = await agent.invoke({
    messages: [new HumanMessage(userMessage)],
  });

  // 解析结果中的元数据和拆分指令
  const metadata = extractMetadataFromMessages(result.messages);
  const splitInstructions = extractSplitInstructionsFromMessages(result.messages);

  return {
    messages: result.messages,
    metadata,
    splitInstructions,
  };
}

/**
 * 从消息中提取元数据
 */
function extractMetadataFromMessages(
  messages: BaseMessage[]
): Partial<ProcessedBookArtifact['metadata']> {
  const metadata: Partial<ProcessedBookArtifact['metadata']> = {};
  
  for (const msg of messages) {
    if (msg instanceof AIMessage && msg.tool_calls) {
      for (const call of msg.tool_calls) {
        if (call.name === 'record_metadata') {
          const args = call.args as { title?: string; authors?: string[] };
          if (args.title) metadata.title = args.title;
          if (args.authors) metadata.authors = args.authors;
        }
      }
    }
  }
  
  return metadata;
}

/**
 * 从消息中提取拆分指令
 */
function extractSplitInstructionsFromMessages(
  messages: BaseMessage[]
): SplitInstruction[] {
  const instructions: SplitInstruction[] = [];
  
  for (const msg of messages) {
    if (msg instanceof AIMessage && msg.tool_calls) {
      for (const call of msg.tool_calls) {
        // 支持批量创建拆分指令
        if (call.name === 'create_split_instructions') {
          const args = call.args as {
            instructions: Array<{
              id: string;
              startLine: number;
              endLine: number;
              chapterTitle: string;
              chapterLevel: number;
              breadcrumb?: string[];
              removeNoise?: boolean;
            }>;
          };
          
          for (const inst of args.instructions) {
            instructions.push({
              id: inst.id,
              startLine: inst.startLine,
              endLine: inst.endLine,
              context: {
                bookTitle: '',
                chapterTitle: inst.chapterTitle,
                chapterLevel: inst.chapterLevel,
                breadcrumb: inst.breadcrumb || [],
              },
              cleaningRules: {
                removeNoiseLines: inst.removeNoise ?? true,
                fixBrokenTables: false,
              },
            });
          }
        }
      }
    }
  }
  
  return instructions;
}

/**
 * 流式运行文档处理 Agent
 */
export async function* streamProcessDocument(
  markdownContent: string,
  options: ProcessOptions = {}
): AsyncGenerator<{
  type: 'message' | 'tool_call' | 'tool_result' | 'complete' | 'engine';
  content: unknown;
}> {
  const docId = options.docId || `doc_${Date.now()}`;
  
  // 创建引擎
  const engine = new ShadowDocEngine(docId, markdownContent);
  
  // 返回引擎实例供后续使用
  yield {
    type: 'engine',
    content: engine,
  };
  
  // 创建 Agent
  const agent = createDocumentAgent(engine, {
    modelName: options.modelName,
    temperature: options.temperature,
    apiKey: options.apiKey,
    baseURL: options.baseURL,
  });

  // 初始消息
  const userMessage = options.userPrompt || '请分析这个文档的结构，提取元数据，并生成拆分计划。';
  
  // 流式运行
  const stream = await agent.stream({
    messages: [new HumanMessage(userMessage)],
  });

  for await (const chunk of stream) {
    if ('agent' in chunk) {
      const agentMessages = chunk.agent.messages;
      for (const msg of agentMessages) {
        if (msg instanceof AIMessage) {
          if (msg.tool_calls?.length) {
            for (const call of msg.tool_calls) {
              yield {
                type: 'tool_call',
                content: { name: call.name, args: call.args },
              };
            }
          } else if (msg.content) {
            yield {
              type: 'message',
              content: msg.content,
            };
          }
        }
      }
    }
    
    if ('tools' in chunk) {
      const toolMessages = chunk.tools.messages;
      for (const msg of toolMessages) {
        yield {
          type: 'tool_result',
          content: msg.content,
        };
      }
    }
  }

  yield {
    type: 'complete',
    content: null,
  };
}

/**
 * 从文件流式处理文档
 */
export async function* streamProcessFile(
  filePath: string,
  options: ProcessOptions = {}
): AsyncGenerator<{
  type: 'message' | 'tool_call' | 'tool_result' | 'complete' | 'engine';
  content: unknown;
}> {
  // 读取文件内容
  const content = await readFile(filePath, 'utf-8');
  const docId = options.docId || filePath.split('/').pop()?.replace(/\.md$/i, '') || 'doc';
  
  // 使用已有的流式处理函数
  yield* streamProcessDocument(content, { ...options, docId });
}

/**
 * 从文件处理文档
 */
export async function processFile(
  filePath: string,
  options: ProcessOptions = {}
): Promise<{
  messages: BaseMessage[];
  metadata: Partial<ProcessedBookArtifact['metadata']>;
  splitInstructions: SplitInstruction[];
  engine: ShadowDocEngine;
}> {
  const content = await readFile(filePath, 'utf-8');
  const docId = options.docId || filePath.split('/').pop()?.replace(/\.md$/i, '') || 'doc';
  
  const result = await processDocument(content, { ...options, docId });
  const engine = new ShadowDocEngine(docId, content);
  
  return { ...result, engine };
}
