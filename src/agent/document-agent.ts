/**
 * ShadowDoc Document Processing Agent
 * 基于 LangGraph 的文档处理 Agent
 */

import { readFile } from 'fs/promises';
import { ChatOpenAI } from '@langchain/openai';
import { HumanMessage, AIMessage, BaseMessage, SystemMessage, trimMessages } from '@langchain/core/messages';
import { StateGraph, END, START, Annotation } from '@langchain/langgraph';
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { ToolMessage } from '@langchain/core/messages/tool';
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
  /** TOC 行号范围 [startLine, endLine]，帮助 LLM 识别目录位置 */
  tocRange?: [number, number];
  /** 前置内容合并级别: 0=不合并, 1=按类别分组, 2=全部合并 */
  frontMatterLevel?: 0 | 1 | 2;
  /** 是否将 Part 单独拆分为文件，默认 false（仅在章节命名中体现） */
  splitPart?: boolean;
}

function serializeMessageForLog(msg: BaseMessage) {
  return {
    type: msg.getType?.() ?? 'unknown',
    id: (msg as any).id,
    content: msg.content,
    additional_kwargs: msg.additional_kwargs,
  };
}

function serializeLlmMessage(msg: AIMessage) {
  return {
    type: msg.getType?.() ?? 'ai',
    id: (msg as any).id,
    content: msg.content,
    tool_calls: msg.tool_calls,
    response_metadata: msg.response_metadata,
    usage_metadata: msg.usage_metadata,
    additional_kwargs: msg.additional_kwargs,
    input_messages: (msg.additional_kwargs?.shadowdoc_input_messages as unknown[]) ?? undefined,
  };
}

/**
 * Agent 状态定义
 */
const AgentStateAnnotation = Annotation.Root({
  messages: Annotation<BaseMessage[]>({
    reducer: (x, y) => x.concat(y),
    default: () => [],
  }),
  terminalTriggered: Annotation<boolean>({
    reducer: (_, y) => y,
    default: () => false,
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

function approximateTokenCount(messages: BaseMessage[]) {
  let total = 0;
  for (const msg of messages) {
    const content = msg.content;
    if (typeof content === 'string') {
      total += Math.ceil(content.length / 4);
    } else if (Array.isArray(content)) {
      total += 200;
    } else if (content == null) {
      total += 0;
    } else {
      total += 200;
    }
  }
  return total;
}

function sanitizeToolCallingMessages(messages: BaseMessage[]): BaseMessage[] {
  const result: BaseMessage[] = [];

  let pendingToolCallStartIndex: number | null = null;
  let pendingToolCallIds: Set<string> | null = null;

  const getToolCallId = (msg: ToolMessage): string | undefined => {
    return (
      (msg as unknown as { tool_call_id?: string }).tool_call_id ||
      (msg as unknown as { toolCallId?: string }).toolCallId ||
      ((msg.additional_kwargs as { tool_call_id?: string } | undefined)?.tool_call_id)
    );
  };

  const dropPendingToolCallBlockIfIncomplete = () => {
    if (pendingToolCallStartIndex == null || pendingToolCallIds == null) return;
    if (pendingToolCallIds.size === 0) {
      pendingToolCallStartIndex = null;
      pendingToolCallIds = null;
      return;
    }
    // Tool call 交互不完整（tool message 被裁剪掉了），删除该 AI(tool_calls) 以及其后已保留的 tool messages
    result.splice(pendingToolCallStartIndex);
    pendingToolCallStartIndex = null;
    pendingToolCallIds = null;
  };

  for (const msg of messages) {
    if (msg instanceof AIMessage && msg.tool_calls?.length) {
      // 如果上一个 tool-call block 未完整闭合，先丢弃它，避免无效序列
      dropPendingToolCallBlockIfIncomplete();

      pendingToolCallStartIndex = result.length;
      pendingToolCallIds = new Set(
        msg.tool_calls
          .map(tc => (tc as unknown as { id?: string }).id)
          .filter((id): id is string => Boolean(id))
      );
      result.push(msg);
      continue;
    }

    if (msg instanceof ToolMessage) {
      const toolCallId = getToolCallId(msg);
      if (pendingToolCallIds && toolCallId && pendingToolCallIds.has(toolCallId)) {
        result.push(msg);
        pendingToolCallIds.delete(toolCallId);
        if (pendingToolCallIds.size === 0) {
          pendingToolCallStartIndex = null;
          pendingToolCallIds = null;
        }
      }
      // orphan tool message: drop
      continue;
    }

    // tool-call block 中间出现了非 tool message，说明 tool messages 被裁剪掉了
    dropPendingToolCallBlockIfIncomplete();
    result.push(msg);
  }

  // 结束时若仍有未满足的 tool_call_id，则删除该 block
  dropPendingToolCallBlockIfIncomplete();
  return result;
}

function stripToolCallExtras(msg: AIMessage): AIMessage {
  // LangChain 的 tool_calls 通常只需要 id/name/args。某些兼容接口（如 Gemini）会在 tool_calls 上附带
  // 体积巨大的 extra_content（例如 thought_signature），不仅会污染 full-log，也可能造成后续序列膨胀。
  if (msg.tool_calls?.length) {
    msg.tool_calls = msg.tool_calls.map(tc => ({
      id: (tc as unknown as { id?: string }).id,
      name: tc.name,
      args: tc.args,
    }));
  }

  const ak = msg.additional_kwargs as
    | { tool_calls?: Array<Record<string, unknown>>; [k: string]: unknown }
    | undefined;
  if (ak?.tool_calls?.length) {
    ak.tool_calls = ak.tool_calls.map(call => {
      const id = (call as { id?: unknown }).id;
      const type = (call as { type?: unknown }).type;
      const fn = (call as { function?: unknown }).function;
      return {
        id,
        type,
        function: fn,
      };
    });
  }

  return msg;
}

/**
 * 生成系统提示词
 */
function generateSystemPrompt(
  frontMatterLevel: 0 | 1 | 2 = 1,
  tocInfo?: { range: [number, number]; content: string },
  splitPart: boolean = false
): string {
  const basePrompt = `你是一个专业的文档结构分析专家。你的任务是分析 Markdown 文档，提取元数据，并生成拆分计划。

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

## 关键输出约束：

- 当你准备输出“元数据”和“拆分计划”时，**不要**用自然语言长段落列出结果。
- 你必须通过工具来输出结果：
  - 使用 record_metadata 记录书名、作者等元数据
  - 使用 create_split_instructions 一次性批量创建所有拆分指令
- 如果你的回答可能很长，请优先调用工具输出结构化结果，避免因为输出长度限制而被截断。

`;

  // 根据前置内容合并级别生成不同的指导
  let frontMatterGuide = '';
  
  if (frontMatterLevel === 0) {
    frontMatterGuide = `## 前置内容处理（级别 0：不合并）

TOC 之前的内容应尽量识别并单独拆分：
- cover: 封面
- title-page: 扉页
- copyright-page: 版权页
- dedication: 献词
- foreword: 序言
- preface: 自序
- acknowledgements: 致谢
- toc: 目录

无法明确分类的内容使用 chapterType: 'other'。

`;
  } else if (frontMatterLevel === 1) {
    frontMatterGuide = `## 前置内容处理（级别 1：按类别分组）

TOC 之前的内容按类别合并为以下几个部分：
1. **title-matter**: 封面、扉页、版权页等书籍信息（从第0行开始）
2. **prelims**: 献词、序言、自序、致谢等前言内容（如果存在）
3. **toc**: 目录单独作为一个拆分

如果某些内容无法归类，合并到最近的分组中。

`;
  } else {
    frontMatterGuide = `## 前置内容处理（级别 2：全部合并）

将 TOC 之前的所有内容（包括封面、版权、序言等）合并为一个拆分：
- id: front-matter
- chapterType: front-matter
- 从第 0 行开始，到 TOC 结束行

`;
  }

  // 根据 splitPart 生成正文拆分指导
  let mainContentGuide = '';
  if (splitPart) {
    mainContentGuide = `## 正文内容（严格按 TOC 章节拆分）：

- **只拆分 TOC 中列出的章节**
- Part/部分：作为顶级拆分单元（level: 1），单独拆分为文件
- Chapter/章：作为主要拆分单元（level: 2）
- **不要拆分章节内的小节**，即使它们有标题也不单独拆分
- 章节内的所有内容（包括小节标题）都属于该章节
- 章节 ID 格式：part1_chapter_01（体现所属 Part）

`;
  } else {
    mainContentGuide = `## 正文内容（严格按 TOC 章节拆分）：

- **只拆分 TOC 中列出的 Chapter/章节**
- **Part/部分不单独拆分为文件**，Part 的内容合并到其下第一个章节
- Chapter/章：作为主要拆分单元（level: 2）
- **不要拆分章节内的小节**，即使它们有标题也不单独拆分
- 章节内的所有内容（包括小节标题）都属于该章节
- 章节 ID 格式：part1_chapter_01（在 ID 中体现所属 Part）

`;
  }

  const restPrompt = `## 后置内容（如果 TOC 中有列出则拆分）：

- references/bibliography: 参考文献
- index: 索引
- appendix: 附录
- glossary: 术语表

## 处理不完整文档：

- 文档可能不完整，TOC 中列出的章节可能在实际内容中不存在
- 只为**实际存在于文档中**的章节创建拆分指令
- 如果 TOC 中的某个章节在文档内容中找不到，跳过该章节

## 输出要求：

1. 识别文档的标题、作者等元数据
2. 确保拆分覆盖从第 0 行到最后一行的所有内容
3. 基于 TOC 分析文档的章节结构
4. 为所有部分创建拆分指令

请开始分析文档。`;

  // 如果提供了 TOC 信息，添加到提示词中
  let tocSection = '';
  if (tocInfo) {
    const [tocStart, tocEnd] = tocInfo.range;
    tocSection = `

## TOC 信息（已提供）

位置：行 ${tocStart}-${tocEnd}

TOC 内容：
${tocInfo.content}

请基于以上目录内容进行拆分。目录之前的内容（第0行到第${tocStart - 1}行）作为前置内容处理。
`;
  }

  return basePrompt + frontMatterGuide + mainContentGuide + restPrompt + tocSection;
}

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
    maxOutputTokens?: number;
    frontMatterLevel?: 0 | 1 | 2;
    tocInfo?: { range: [number, number]; content: string };
    splitPart?: boolean;
  } = {}
) {
  // 生成系统提示词
  const systemPrompt = generateSystemPrompt(
    options.frontMatterLevel ?? 1,
    options.tocInfo,
    options.splitPart ?? false
  );
  
  // 创建 LLM
  const llm = new ChatOpenAI({
    modelName: options.modelName || process.env.OPENAI_MODEL,
    temperature: options.temperature ?? 0,
    openAIApiKey: options.apiKey || process.env.OPENAI_API_KEY,
    // 对兼容接口（尤其 Gemini thinking/reasoning）做硬上限，避免 completionTokens 爆炸
    maxTokens: options.maxOutputTokens ?? 8192,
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
      ? [new SystemMessage(systemPrompt), ...messages]
      : messages;

    const systemMsg = allMessages[0] instanceof SystemMessage ? allMessages[0] : undefined;
    const toTrim = systemMsg ? allMessages.slice(1) : allMessages;
    const trimmed = await trimMessages(toTrim, {
      strategy: 'last',
      maxTokens: 9000,
      startOn: 'human',
      endOn: ['human', 'tool'],
      tokenCounter: approximateTokenCount,
    });
    const sanitized = sanitizeToolCallingMessages(trimmed);
    const llmInputMessages = systemMsg ? [systemMsg, ...sanitized] : sanitized;
    
    const response = await llmWithTools.invoke(llmInputMessages);
    const hasTerminalCall =
      response instanceof AIMessage &&
      response.tool_calls?.some(call => call.name === 'create_split_instructions');
    
    if (response instanceof AIMessage) {
      stripToolCallExtras(response);
      const serializedInputs = llmInputMessages.map(serializeMessageForLog);
      response.additional_kwargs = {
        ...response.additional_kwargs,
        shadowdoc_input_messages: serializedInputs,
      };
    }
    
    return {
      messages: [response],
      terminalTriggered: hasTerminalCall || state.terminalTriggered,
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
    // 检查消息历史中是否有终结性工具调用
    for (const msg of state.messages) {
      if (msg instanceof AIMessage && msg.tool_calls?.length) {
        const hasTerminal = msg.tool_calls.some(
          call => call.name === 'create_split_instructions'
        );
        if (hasTerminal) {
          // 终结性工具已执行，直接结束
          return 'end';
        }
      }
    }
    
    // 也检查 terminalTriggered 标记
    if (state.terminalTriggered) {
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
  
  // 如果指定了 TOC 范围，提取 TOC 内容（不带行号）
  let tocInfo: { range: [number, number]; content: string } | undefined;
  if (options.tocRange) {
    const [tocStart, tocEnd] = options.tocRange;
    const tocContent = engine.getRawContent(
      Array.from({ length: tocEnd - tocStart + 1 }, (_, i) => tocStart + i)
    );
    tocInfo = { range: options.tocRange, content: tocContent };
  }
  
  // 创建 Agent
  const agent = createDocumentAgent(engine, {
    modelName: options.modelName || process.env.OPENAI_MODEL,
    temperature: options.temperature,
    apiKey: options.apiKey || process.env.OPENAI_API_KEY,
    baseURL: options.baseURL || process.env.OPENAI_BASE_URL,
    frontMatterLevel: options.frontMatterLevel,
    tocInfo,
    splitPart: options.splitPart,
  });

  // 构建初始消息 (processDocument)
  const userMessage = options.userPrompt || '请分析这个文档的结构，提取元数据，并生成拆分计划。';
  
  // 运行 Agent (processDocument)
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
  type:
    | 'message'
    | 'tool_call'
    | 'tool_result'
    | 'complete'
    | 'engine'
    | 'system_prompt';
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
  
  // 如果指定了 TOC 范围，提取 TOC 内容（不带行号）
  let tocInfo: { range: [number, number]; content: string } | undefined;
  if (options.tocRange) {
    const [tocStart, tocEnd] = options.tocRange;
    const tocContent = engine.getRawContent(
      Array.from({ length: tocEnd - tocStart + 1 }, (_, i) => tocStart + i)
    );
    tocInfo = { range: options.tocRange, content: tocContent };
  }
  
  // 生成系统提示词
  const systemPrompt = generateSystemPrompt(
    options.frontMatterLevel ?? 1,
    tocInfo,
    options.splitPart ?? false
  );
  
  // 输出系统提示词
  yield {
    type: 'system_prompt',
    content: systemPrompt,
  };
  
  // 创建 Agent
  const agent = createDocumentAgent(engine, {
    modelName: options.modelName,
    temperature: options.temperature,
    apiKey: options.apiKey,
    baseURL: options.baseURL,
    frontMatterLevel: options.frontMatterLevel,
    tocInfo,
    splitPart: options.splitPart,
  });

  // 构建初始消息 (streamProcessDocument)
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
          const serialized = serializeLlmMessage(msg);
          yield {
            type: 'message',
            content: serialized,
          };

          if (msg.tool_calls?.length) {
            for (const call of msg.tool_calls) {
              yield {
                type: 'tool_call',
                content: { name: call.name, args: call.args },
              };
            }
          }
        }
      }
    }
    
    if ('tools' in chunk) {
      const toolMessages = chunk.tools.messages;
      for (const msg of toolMessages) {
        if (msg instanceof ToolMessage) {
          yield {
            type: 'tool_result',
            content: msg.content,
          };
          continue;
        }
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
  type: 'message' | 'tool_call' | 'tool_result' | 'complete' | 'engine' | 'system_prompt';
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
