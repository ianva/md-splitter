/**
 * ShadowDoc Document Processing Agent
 * 基于 LangGraph 的文档处理 Agent
 */

import { ChatOpenAI } from '@langchain/openai';
import { HumanMessage, AIMessage, BaseMessage, SystemMessage } from '@langchain/core/messages';
import { StateGraph, END, START, Annotation } from '@langchain/langgraph';
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { ShadowDocEngine } from '../engine/shadow-doc-engine';
import { createShadowDocTools } from '../tools/shadow-doc-tools';
import { SplitInstruction, ProcessedBookArtifact } from '../types';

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

## 你的工作流程：

1. **骨架分析阶段**：首先调用 get_document_skeleton 获取文档的整体结构
2. **详细扫描阶段**：使用 scan_shadow_window 查看关键区域的上下文
3. **内容检查阶段**：必要时使用 inspect_raw_content 查看原始内容
4. **搜索定位阶段**：使用 search_pattern 定位特定内容
5. **元数据提取**：使用 record_metadata 记录识别到的元数据
6. **拆分规划阶段**：使用 create_split_instruction 创建拆分指令

## 工具使用原则：

- **低成本优先**：优先使用 get_document_skeleton 和 scan_shadow_window
- **按需深入**：只有确实需要时才使用 inspect_raw_content
- **精准定位**：使用 search_pattern 快速找到目标内容

## 输出要求：

1. 识别文档的标题、作者等元数据
2. 分析文档的章节结构
3. 为每个主要章节创建拆分指令
4. 标记可能的噪声内容（页码、页眉等）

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
   * 路由函数：决定下一步
   */
  function shouldContinue(state: AgentState): 'tools' | 'end' {
    const lastMessage = state.messages[state.messages.length - 1];
    
    // 检查是否有工具调用
    if (lastMessage instanceof AIMessage && lastMessage.tool_calls?.length) {
      return 'tools';
    }
    
    return 'end';
  }

  // 构建状态图
  const workflow = new StateGraph(AgentStateAnnotation)
    .addNode('agent', agentNode)
    .addNode('tools', toolNode)
    .addEdge(START, 'agent')
    .addConditionalEdges('agent', shouldContinue, {
      tools: 'tools',
      end: END,
    })
    .addEdge('tools', 'agent');

  // 编译图
  const app = workflow.compile();

  return app;
}

/**
 * 运行文档处理 Agent
 */
export async function processDocument(
  markdownContent: string,
  options: {
    docId?: string;
    modelName?: string;
    temperature?: number;
    apiKey?: string;
    baseURL?: string;
    userPrompt?: string;
  } = {}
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
        if (call.name === 'create_split_instruction') {
          const args = call.args as {
            id: string;
            startLine: number;
            endLine: number;
            chapterTitle: string;
            chapterLevel: number;
            breadcrumb?: string[];
            removeNoise?: boolean;
          };
          
          instructions.push({
            id: args.id,
            startLine: args.startLine,
            endLine: args.endLine,
            context: {
              bookTitle: '', // 需要从元数据填充
              chapterTitle: args.chapterTitle,
              chapterLevel: args.chapterLevel,
              breadcrumb: args.breadcrumb || [],
            },
            cleaningRules: {
              removeNoiseLines: args.removeNoise ?? true,
              fixBrokenTables: false,
            },
          });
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
  options: {
    docId?: string;
    modelName?: string;
    temperature?: number;
    apiKey?: string;
    baseURL?: string;
    userPrompt?: string;
  } = {}
): AsyncGenerator<{
  type: 'message' | 'tool_call' | 'tool_result' | 'complete';
  content: unknown;
}> {
  const docId = options.docId || `doc_${Date.now()}`;
  
  // 创建引擎
  const engine = new ShadowDocEngine(docId, markdownContent);
  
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
