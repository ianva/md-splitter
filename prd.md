# Technical Design Document: ShadowDoc Engine

## Introduction 
一个专门针对 PDF 转 Markdown（如 MinerU 输出）后的大型非结构化文档处理中间件。

**用途**和**目的**概括如下：

### 1. 核心目的：解决“大文档、小窗口”的矛盾
* **降低 Token 成本**：旨在让 LLM 处理几百页的书籍时，**不需要**一次性读取全文。通过构建“影子索引”（仅包含行号、类型、前 50 字预览），将上下文消耗降低 90% 以上。
* **LLM 角色转型**：将 LLM 从“阅读器”（试图背诵全文）转变为“决策器”（像数据库管理员一样查询结构、下达指令）。

### 2. 具体用途：非结构化文档的“逆向工程”
* **精准拆分（Smart Splitting）**：利用 LLM 的认知能力（理解目录语义）配合 Python 的绝对行号定位，解决传统正则拆分无法处理的“目录层级混乱”和“标题识别错误”问题。
* **噪声清洗（De-noising）**：自动识别并标记 OCR 过程中混入正文的页码、页眉（Noise），允许 Agent 在拆分时一键过滤，生成干净的文本。
* **上下文增强（Context Injection）**：在拆分后的碎片文件（Chunks）中自动回填元数据（如书名、章节层级），解决 RAG 检索时“切片丢失上下文”的痛点。

**一句话总结：**
这是一个让 LLM 能够以**极低成本**和**极高精度**，像人类编辑一样“翻阅”和“整理”乱序 Markdown 文档，最终生成完美的结构化知识库（`meta.json` + 清洗后的分章节文档）的智能引擎。

## 1. Domain Models

这是内存中对文档的建模。它极其轻量，一份 500 页的书籍在内存中可能仅占用几 MB，非常适合快速传递给 Agent。

````typescript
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
  indentLabel: number;

  /** * 预处理截断的内容预览 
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

  /** * 预计算的骨架树 (仅包含 HEADER 类型)
   * 用于快速给 Agent 提供宏观视角
   */
  skeleton: LineNode[]; 
}
````

-----

## 2. Agent Tool Interfaces 

这些是暴露给 LLM Agent 调用的函数签名。Agent 通过这些 API 像操作数据库一样操作文档。

```typescript
export interface IShadowDocEngine {

  /**
   * 工具 1: 获取宏观骨架
   * Agent 任务开始时必须调用，建立对文档结构的认知。
   */
  getDocumentSkeleton(): Promise<{
    structure: LineNode[]; // 仅返回 H1-H6
    totalLines: number;
    estimatedTotalTokens: number;
  }>;

  /**
   * 工具 2: 影子扫描 (低成本)
   * Agent 用此工具查看特定区域的上下文 (如查看 Chapter 1 标题周围是否有页码干扰)。
   * @param centerLine - 关注的中心行号
   * @param windowSize - 上下各扩展多少行 (默认 10)
   */
  scanShadowWindow(centerLine: number, windowSize?: number): Promise<{
    startLine: number;
    endLine: number;
    lines: LineNode[]; // 返回轻量级的 Node，不包含完整文本
  }>;

  /**
   * 工具 3: 显微镜查阅 (高成本)
   * 只有当 Agent 需要提取摘要或阅读详细内容时调用。
   * 读取原始 Markdown 内容。
   */
  inspectRawContent(lineIndices: number[]): Promise<string>;

  /**
   * 工具 4: 特征搜索
   * 快速定位特定内容的行号，替代 Agent 的肉眼搜索。
   * @param pattern - 正则表达式或关键词
   * @param range - [start, end] 搜索范围
   * @param filterType - (可选) 仅搜索特定类型的行 (如只搜 HEADER)
   */
  searchPattern(
    pattern: string, 
    range?: [number, number],
    filterType?: LineType
  ): Promise<number[]>;
}
```

-----

## 3. Output & Action Models 

Agent 分析完结构后，需要输出具体的“拆分计划”和“元数据”。

```typescript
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
    [key: string]: any;
  };
  toc: any[]; // 嵌套的目录树
  chapters: {
    id: string;
    filename: string;
    contentTokenCount: number;
    summary?: string; // 由 Agent 另外生成的摘要
  }[];
}
```
