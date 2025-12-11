/**
 * ShadowDoc Agent Tools
 * 为 LangGraph Agent 提供的工具定义
 */

import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { ShadowDocEngine } from '../engine/shadow-doc-engine';
import { LineType, SplitInstruction, ChapterType } from '../types';

/**
 * 创建 ShadowDoc 工具集
 * @param engine - ShadowDocEngine 实例
 */
export function createShadowDocTools(engine: ShadowDocEngine) {
  /**
   * 工具 1: 获取文档骨架
   * Agent 任务开始时必须调用，建立对文档结构的认知
   */
  const getDocumentSkeleton = tool(
    async () => {
      const result = await engine.getDocumentSkeleton();
      
      // 格式化输出，便于 LLM 理解
      const structureText = result.structure
        .map(node => {
          const indent = '  '.repeat(node.indentLevel - 1);
          return `${indent}[L${node.index}] H${node.indentLevel}: ${node.preview}`;
        })
        .join('\n');
      
      return JSON.stringify({
        summary: `文档共 ${result.totalLines} 行，预估 ${result.estimatedTotalTokens} tokens`,
        headerCount: result.structure.length,
        structure: structureText,
        rawStructure: result.structure,
      }, null, 2);
    },
    {
      name: 'get_document_skeleton',
      description: `获取文档的宏观骨架结构。返回所有标题(H1-H6)的层级和预览。
这是分析文档的第一步，用于建立对文档整体结构的认知。
返回内容包括：总行数、预估Token数、标题层级结构。`,
      schema: z.object({}),
    }
  );

  /**
   * 工具 2: 影子扫描
   * 查看特定区域的上下文
   */
  const scanShadowWindow = tool(
    async ({ centerLine, windowSize }) => {
      const result = await engine.scanShadowWindow(centerLine, windowSize ?? 10);
      
      const linesText = result.lines
        .map(node => {
          const typeTag = `[${node.type}]`.padEnd(12);
          return `L${node.index.toString().padStart(5)}: ${typeTag} ${node.preview}`;
        })
        .join('\n');
      
      return JSON.stringify({
        range: `行 ${result.startLine} - ${result.endLine}`,
        lineCount: result.lines.length,
        content: linesText,
        rawLines: result.lines,
      }, null, 2);
    },
    {
      name: 'scan_shadow_window',
      description: `影子扫描：查看指定行号周围的上下文（低成本操作）。
返回轻量级的行信息，包括行号、类型、预览文本。
用于快速了解某个区域的内容结构，如检查标题周围是否有噪声。`,
      schema: z.object({
        centerLine: z.number().describe('关注的中心行号'),
        windowSize: z.number().nullable().optional().default(10).describe('上下各扩展多少行，默认10'),
      }),
    }
  );

  /**
   * 工具 3: 显微镜查阅
   * 读取原始内容
   */
  const inspectRawContent = tool(
    async ({ lineIndices }) => {
      const content = await engine.inspectRawContent(lineIndices);
      return JSON.stringify({
        requestedLines: lineIndices.length,
        content: content,
      }, null, 2);
    },
    {
      name: 'inspect_raw_content',
      description: `显微镜查阅：读取指定行的原始 Markdown 内容（高成本操作）。
只有当需要提取摘要或阅读详细内容时才调用。
返回完整的原始文本，带行号前缀。`,
      schema: z.object({
        lineIndices: z.array(z.number()).describe('需要查看的行号数组'),
      }),
    }
  );

  /**
   * 工具 4: 特征搜索
   */
  const searchPattern = tool(
    async ({ pattern, startLine, endLine, filterType }) => {
      const range: [number, number] | undefined = 
        (startLine != null && endLine != null)
          ? [startLine, endLine] 
          : undefined;
      
      const lineType = filterType ? (filterType as LineType) : undefined;
      const results = await engine.searchPattern(pattern, range, lineType);
      
      // 获取匹配行的预览
      const doc = engine.getShadowDocument();
      const matches = results.map(idx => ({
        line: idx,
        preview: doc.lines[idx]?.preview || '',
        type: doc.lines[idx]?.type || 'UNKNOWN',
      }));
      
      return JSON.stringify({
        pattern,
        matchCount: results.length,
        matches: matches.slice(0, 50), // 限制返回数量
        truncated: results.length > 50,
      }, null, 2);
    },
    {
      name: 'search_pattern',
      description: `特征搜索：使用正则表达式或关键词快速定位特定内容的行号。
可以指定搜索范围和行类型过滤。
返回匹配的行号列表和预览。`,
      schema: z.object({
        pattern: z.string().describe('正则表达式或关键词'),
        startLine: z.number().nullable().optional().describe('搜索范围起始行'),
        endLine: z.number().nullable().optional().describe('搜索范围结束行'),
        filterType: z.enum([
          'HEADER', 'TEXT', 'LIST_ITEM', 'CODE', 'IMAGE', 
          'TABLE', 'EMPTY', 'NOISE', 'TOC_ITEM'
        ]).nullable().optional().describe('仅搜索特定类型的行'),
      }),
    }
  );

  /**
   * 工具 5: 提取元数据
   * Agent 用于记录识别到的元数据
   */
  const recordMetadata = tool(
    async ({ title, authors, additionalInfo }) => {
      return JSON.stringify({
        status: 'recorded',
        metadata: {
          title,
          authors: authors || [],
          ...additionalInfo,
        },
      }, null, 2);
    },
    {
      name: 'record_metadata',
      description: `记录从文档中识别到的元数据。
用于保存书名、作者等信息。`,
      schema: z.object({
        title: z.string().describe('文档/书籍标题'),
        authors: z.array(z.string()).nullable().optional().describe('作者列表'),
        additionalInfo: z.record(z.unknown()).nullable().optional().describe('其他元数据'),
      }),
    }
  );

  /**
   * 工具 6: 批量创建拆分指令
   */
  // 从起始行推导章节层级和标题
  const inferFromStartLine = async (startLine: number): Promise<{ level: number; title: string }> => {
    const skeleton = await engine.getDocumentSkeleton();
    const node = skeleton.structure.find(n => n.index === startLine);
    if (node) {
      let title = node.preview;
      if (title.endsWith('...')) {
        // 如果被截断，从原始内容获取完整标题
        const rawLine = engine.getRawContent([startLine]);
        title = rawLine.replace(/^#+\s*/, '').trim();
      } else {
        // 去掉 Markdown 标题前缀 (# ## ### 等)
        title = title.replace(/^#+\s*/, '').trim();
      }
      return { level: node.indentLevel, title };
    }
    // 非标题行，尝试从原始内容提取
    const rawLine = engine.getRawContent([startLine]);
    const headerMatch = rawLine.match(/^(#+)\s*(.+)/);
    if (headerMatch) {
      return { level: headerMatch[1].length, title: headerMatch[2].trim() };
    }
    // 默认返回原始行内容作为标题
    return { level: 2, title: rawLine.trim() || 'Untitled' };
  };

  // 构建面包屑导航
  const buildBreadcrumbs = (instructions: Array<{ id: string; title: string; level: number }>): Map<string, string[]> => {
    const breadcrumbMap = new Map<string, string[]>();
    const stack: Array<{ level: number; title: string }> = [];
    
    for (const inst of instructions) {
      // 弹出层级 >= 当前层级的项
      while (stack.length > 0 && stack[stack.length - 1].level >= inst.level) {
        stack.pop();
      }
      // 构建面包屑
      const breadcrumb = [...stack.map(s => s.title), inst.title];
      breadcrumbMap.set(inst.id, breadcrumb);
      // 压入当前项
      stack.push({ level: inst.level, title: inst.title });
    }
    
    return breadcrumbMap;
  };

  // ChapterType 枚举值
  const chapterTypes = [
    'cover', 'title-page', 'copyright-page', 'colophon',
    'dedication', 'epigraph', 'foreword', 'preface', 'introduction', 'preamble', 'acknowledgements',
    'part', 'chapter', 'text',
    'afterword', 'epilogue', 'conclusion',
    'appendix', 'notes', 'glossary', 'bibliography', 'index',
    'toc', 'loi', 'lot',
    'front-matter', 'title-matter', 'prelims',
    'other'
  ] as const;

  const createSplitInstructions = tool(
    async (input: {
      instructions: Array<{
        id: string;
        pos: number[];  // [起始行, 结束行]
        type: ChapterType;
      }>;
    }) => {
      // 从起始行推导层级和标题
      const withInferred = await Promise.all(
        input.instructions.map(async (inst) => {
          const { level, title } = await inferFromStartLine(inst.pos[0]);
          return { ...inst, level, title };
        })
      );
      
      // 构建面包屑
      const breadcrumbMap = buildBreadcrumbs(withInferred);
      
      const results: SplitInstruction[] = withInferred.map((inst) => ({
        id: inst.id,
        chapterType: inst.type,
        startLine: inst.pos[0],
        endLine: inst.pos[1],
        context: {
          bookTitle: '',  // 由 CLI 层填充
          chapterTitle: inst.title,
          chapterLevel: inst.level,
          breadcrumb: breadcrumbMap.get(inst.id) || [],
        },
        cleaningRules: {
          removeNoiseLines: true,
          fixBrokenTables: false,
        },
      }));
      
      return JSON.stringify({
        status: 'instructions_created',
        count: results.length,
        instructions: results,
      }, null, 2);
    },
    {
      name: 'create_split_instructions',
      description: `批量创建拆分指令。字段: id(语义ID), pos([起始行,结束行]), type(章节类型)。标题从起始行自动提取。`,
      schema: z.object({
        instructions: z.array(z.object({
          id: z.string().describe('语义ID'),
          pos: z.array(z.number()).length(2).describe('[起始行,结束行]'),
          type: z.enum(chapterTypes).describe('章节类型: chapter/part/foreword/introduction/toc/appendix等'),
        })).describe('拆分指令数组'),
      }),
    }
  );

  return [
    getDocumentSkeleton,
    scanShadowWindow,
    inspectRawContent,
    searchPattern,
    recordMetadata,
    createSplitInstructions,
  ];
}

/**
 * 工具名称常量
 */
export const TOOL_NAMES = {
  GET_SKELETON: 'get_document_skeleton',
  SCAN_WINDOW: 'scan_shadow_window',
  INSPECT_RAW: 'inspect_raw_content',
  SEARCH_PATTERN: 'search_pattern',
  RECORD_METADATA: 'record_metadata',
  CREATE_SPLITS: 'create_split_instructions',
} as const;
