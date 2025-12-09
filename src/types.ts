/**
 * ShadowDoc Engine - Domain Models
 * 基于 PRD 定义的领域模型
 */

/**
 * 行类型的枚举，由预处理正则或简单的启发式算法决定
 */
export enum LineType {
  HEADER = 'HEADER',       // #, ##, ###
  TEXT = 'TEXT',           // 普通文本段落
  LIST_ITEM = 'LIST_ITEM', // -, 1.
  CODE_BLOCK = 'CODE',     // ``` or indented
  IMAGE = 'IMAGE',         // ![]()
  TABLE_ROW = 'TABLE',     // |---|
  EMPTY = 'EMPTY',         // 空行
  NOISE = 'NOISE',         // 疑似页码、页眉重复内容 (e.g. "Page 42")
  TOC_ITEM = 'TOC_ITEM',   // 疑似目录项 (包含 ...... 或结尾数字)
}

/**
 * 单行数据的影子节点
 * 只有 preview 被发送给 LLM，fullContent 仅在需要时懒加载
 */
export interface LineNode {
  /** 绝对行号 (0-based index)，作为操作的唯一 ID */
  index: number;

  /** 预判的行类型 */
  type: LineType;

  /** 缩进层级或标题层级 (H1=1, H2=2, Text=0) */
  indentLevel: number;

  /** 
   * 预处理截断的内容预览 
   * 规则：保留前 60 个字符，若截断则添加 "..." 
   */
  preview: string;

  /** 预估 Token 数 (用于上下文控制) */
  estimatedTokens: number;

  /** 辅助标记，用于 Agent 快速过滤 */
  tags?: string[]; // e.g., ["starts_with_number", "all_caps"]
}

/**
 * 整个文档的影子结构
 * 这就是 Agent "眼中的书"
 */
export interface ShadowDocument {
  docId: string;
  totalLines: number;
  totalTokens: number;
  
  /** 所有的行节点列表 (Indexed by line number) */
  lines: LineNode[];

  /** 
   * 预计算的骨架树 (仅包含 HEADER 类型)
   * 用于快速给 Agent 提供宏观视角
   */
  skeleton: LineNode[]; 
}

/**
 * 上下文注入配置
 * 用于在拆分后的 Chunk 头部注入信息
 */
export interface ContextInjection {
  bookTitle: string;
  bookAuthor?: string[];
  chapterTitle: string;    // 当前章节标题
  chapterLevel: number;    // 当前章节层级
  breadcrumb: string[];    // 面包屑导航 e.g. ["Part 1", "Chapter 2"]
}

/**
 * 拆分动作指令
 * Agent 通过分析 ShadowDocument 生成此对象
 */
export interface SplitInstruction {
  /** 该切片的语义 ID (e.g. "chapter_01") */
  id: string;
  
  /** 章节类型 */
  chapterType?: ChapterType;
  
  /** 起始行号 (Inclusive) */
  startLine: number;
  
  /** 结束行号 (Inclusive) */
  endLine: number;
  
  /** 需要注入到该切片的元数据 */
  context: ContextInjection;
  
  /** (可选) 对该切片的清洗指令 */
  cleaningRules?: {
    removeNoiseLines: boolean; // 是否利用 LineType.NOISE 自动删除干扰行
    fixBrokenTables: boolean;
  };
}

/**
 * 最终生成的文档结构 (对应之前的 meta.json)
 */
export interface ProcessedBookArtifact {
  metadata: {
    title: string;
    authors: string[];
    [key: string]: unknown;
  };
  toc: TocItem[];
  chapters: ChapterInfo[];
}

export interface TocItem {
  title: string;
  level: number;
  lineIndex: number;
  children?: TocItem[];
}

/**
 * 章节类型枚举
 */
export type ChapterType = 
  // === 封面和版权 ===
  | 'cover'               // 封面
  | 'title-page'          // 扉页
  | 'copyright-page'      // 版权页
  | 'colophon'            // 版本记录页
  // === 前言部分 ===
  | 'dedication'          // 献词页
  | 'epigraph'            // 题词/引言页
  | 'foreword'            // 序言（通常由非作者撰写）
  | 'preface'             // 自序（通常由作者撰写）
  | 'introduction'        // 导言/引论
  | 'preamble'            // 绪论
  | 'acknowledgements'    // 致谢页
  // === 正文 ===
  | 'part'                // 部分分隔页
  | 'chapter'             // 章节
  | 'text'                // 正文（通用）
  // === 后记部分 ===
  | 'afterword'           // 后记/跋
  | 'epilogue'            // 尾声/结语
  | 'conclusion'          // 结论
  // === 附录和索引 ===
  | 'appendix'            // 附录
  | 'notes'               // 注释/脚注/尾注
  | 'glossary'            // 术语表
  | 'bibliography'        // 参考文献
  | 'index'               // 索引页
  // === 目录和列表 ===
  | 'toc'                 // 目录
  | 'loi'                 // 插图列表
  | 'lot'                 // 表格列表
  // === 合并类型 ===
  | 'front-matter'        // 合并的前置内容（level 2）
  | 'title-matter'        // 合并的封面版权部分（level 1）
  | 'prelims'             // 合并的前言部分（level 1）
  // === 其他 ===
  | 'other';              // 其他未分类

/**
 * 前置内容合并级别
 * 0 = none:  不合并，每个部分单独拆分，无法识别的标记为 'other'
 * 1 = group: 按类别分组合并（title-matter + prelims + toc）
 * 2 = all:   全部合并为一个 front-matter（TOC 之前所有内容）
 */
export type FrontMatterLevel = 0 | 1 | 2;

export interface ChapterInfo {
  id: string;
  filename: string;
  contentTokenCount: number;
  summary?: string;
}

/**
 * Agent 工具接口定义
 */
export interface IShadowDocEngine {
  /**
   * 工具 1: 获取宏观骨架
   * Agent 任务开始时必须调用，建立对文档结构的认知。
   */
  getDocumentSkeleton(): Promise<{
    structure: LineNode[];
    totalLines: number;
    estimatedTotalTokens: number;
  }>;

  /**
   * 工具 2: 影子扫描 (低成本)
   * Agent 用此工具查看特定区域的上下文
   */
  scanShadowWindow(centerLine: number, windowSize?: number): Promise<{
    startLine: number;
    endLine: number;
    lines: LineNode[];
  }>;

  /**
   * 工具 3: 显微镜查阅 (高成本)
   * 读取原始 Markdown 内容
   */
  inspectRawContent(lineIndices: number[]): Promise<string>;

  /**
   * 工具 4: 特征搜索
   * 快速定位特定内容的行号
   */
  searchPattern(
    pattern: string, 
    range?: [number, number],
    filterType?: LineType
  ): Promise<number[]>;
}

/**
 * Agent 状态定义 (用于 LangGraph)
 */
export interface AgentState {
  /** 当前处理的文档 */
  document: ShadowDocument | null;
  
  /** 原始 Markdown 内容 (懒加载) */
  rawContent: string[];
  
  /** Agent 已识别的元数据 */
  extractedMetadata: Partial<ProcessedBookArtifact['metadata']>;
  
  /** Agent 生成的拆分指令 */
  splitInstructions: SplitInstruction[];
  
  /** 当前处理阶段 */
  currentPhase: 'init' | 'skeleton_analysis' | 'detail_scan' | 'split_planning' | 'complete';
  
  /** 消息历史 */
  messages: unknown[];
  
  /** 错误信息 */
  error?: string;
}
