/**
 * ShadowDoc Engine - 核心引擎实现
 * 负责解析 Markdown 文档并提供 Agent 工具接口
 */

import { readFile } from 'fs/promises';
import { 
  LineType, 
  LineNode, 
  ShadowDocument, 
  IShadowDocEngine 
} from '../types';

const PREVIEW_LENGTH = 60;

/**
 * 估算文本的 Token 数量 (简单估算: 中文约 1.5 字符/token, 英文约 4 字符/token)
 */
function estimateTokens(text: string): number {
  const chineseChars = (text.match(/[\u4e00-\u9fff]/g) || []).length;
  const otherChars = text.length - chineseChars;
  return Math.ceil(chineseChars / 1.5 + otherChars / 4);
}

/**
 * 生成预览文本
 */
function generatePreview(text: string): string {
  if (text.length <= PREVIEW_LENGTH) {
    return text;
  }
  return text.slice(0, PREVIEW_LENGTH) + '...';
}

/**
 * 检测行类型
 */
function detectLineType(line: string): { type: LineType; indentLevel: number } {
  const trimmed = line.trim();
  
  // 空行
  if (trimmed === '') {
    return { type: LineType.EMPTY, indentLevel: 0 };
  }
  
  // 标题 (# ## ### etc.)
  const headerMatch = trimmed.match(/^(#{1,6})\s+/);
  if (headerMatch) {
    return { type: LineType.HEADER, indentLevel: headerMatch[1].length };
  }
  
  // 代码块
  if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
    return { type: LineType.CODE_BLOCK, indentLevel: 0 };
  }
  
  // 图片
  if (trimmed.match(/^!\[.*\]\(.*\)/)) {
    return { type: LineType.IMAGE, indentLevel: 0 };
  }
  
  // 表格行
  if (trimmed.startsWith('|') || trimmed.match(/^\|?[\s-:|]+\|$/)) {
    return { type: LineType.TABLE_ROW, indentLevel: 0 };
  }
  
  // 列表项
  if (trimmed.match(/^[-*+]\s+/) || trimmed.match(/^\d+\.\s+/)) {
    const leadingSpaces = line.match(/^(\s*)/)?.[1].length || 0;
    return { type: LineType.LIST_ITEM, indentLevel: Math.floor(leadingSpaces / 2) };
  }
  
  // 目录项 (包含 ...... 或结尾数字)
  if (trimmed.match(/\.{3,}/) || trimmed.match(/\s+\d+$/)) {
    return { type: LineType.TOC_ITEM, indentLevel: 0 };
  }
  
  // 噪声 (页码、页眉) - 排除 # 开头的标题
  if (!trimmed.startsWith('#') && (
      trimmed.match(/^(Page|第)\s*\d+\s*$/i) || 
      trimmed.match(/^\d+\s*$/) ||
      trimmed.match(/^[-—]+\s*\d+\s*[-—]+$/)
  )) {
    return { type: LineType.NOISE, indentLevel: 0 };
  }
  
  // 普通文本
  return { type: LineType.TEXT, indentLevel: 0 };
}

/**
 * 生成辅助标记
 */
function generateTags(line: string): string[] {
  const tags: string[] = [];
  const trimmed = line.trim();
  
  if (trimmed.match(/^\d/)) {
    tags.push('starts_with_number');
  }
  if (trimmed === trimmed.toUpperCase() && trimmed.match(/[A-Z]/)) {
    tags.push('all_caps');
  }
  if (trimmed.match(/[【】「」『』]/)) {
    tags.push('cjk_brackets');
  }
  if (trimmed.length < 10) {
    tags.push('short_line');
  }
  
  return tags;
}

/**
 * ShadowDoc Engine 实现类
 */
export class ShadowDocEngine implements IShadowDocEngine {
  private document: ShadowDocument;
  private rawLines: string[];
  private inCodeBlock: boolean = false;

  constructor(docId: string, markdownContent: string) {
    if (typeof markdownContent !== 'string') {
      throw new TypeError(`markdownContent must be a string, got ${typeof markdownContent}`);
    }
    this.rawLines = markdownContent.split('\n');
    this.document = this.parseDocument(docId);
  }

  /**
   * 从文件加载 Markdown 并创建引擎实例
   */
  static async fromFile(filePath: string, docId?: string): Promise<ShadowDocEngine> {
    const content = await readFile(filePath, 'utf-8');
    const id = docId || filePath.split('/').pop()?.replace(/\.md$/i, '') || 'doc';
    return new ShadowDocEngine(id, content);
  }

  /**
   * 解析 Markdown 文档为 ShadowDocument
   */
  private parseDocument(docId: string): ShadowDocument {
    const lines: LineNode[] = [];
    const skeleton: LineNode[] = [];
    let totalTokens = 0;
    this.inCodeBlock = false;

    for (let i = 0; i < this.rawLines.length; i++) {
      const line = this.rawLines[i];
      
      // 处理代码块状态
      if (line.trim().startsWith('```') || line.trim().startsWith('~~~')) {
        this.inCodeBlock = !this.inCodeBlock;
      }
      
      let typeInfo: { type: LineType; indentLevel: number };
      
      if (this.inCodeBlock && !line.trim().startsWith('```') && !line.trim().startsWith('~~~')) {
        typeInfo = { type: LineType.CODE_BLOCK, indentLevel: 0 };
      } else {
        typeInfo = detectLineType(line);
      }
      
      const tokens = estimateTokens(line);
      totalTokens += tokens;
      
      const node: LineNode = {
        index: i,
        type: typeInfo.type,
        indentLevel: typeInfo.indentLevel,
        preview: generatePreview(line),
        estimatedTokens: tokens,
        tags: generateTags(line),
      };
      
      lines.push(node);
      
      // 收集骨架 (仅 HEADER)
      if (typeInfo.type === LineType.HEADER) {
        skeleton.push(node);
      }
    }

    return {
      docId,
      totalLines: lines.length,
      totalTokens,
      lines,
      skeleton,
    };
  }

  /**
   * 工具 1: 获取宏观骨架
   */
  async getDocumentSkeleton(): Promise<{
    structure: LineNode[];
    totalLines: number;
    estimatedTotalTokens: number;
  }> {
    return {
      structure: this.document.skeleton,
      totalLines: this.document.totalLines,
      estimatedTotalTokens: this.document.totalTokens,
    };
  }

  /**
   * 工具 2: 影子扫描
   */
  async scanShadowWindow(centerLine: number, windowSize: number = 10): Promise<{
    startLine: number;
    endLine: number;
    lines: LineNode[];
  }> {
    const startLine = Math.max(0, centerLine - windowSize);
    const endLine = Math.min(this.document.totalLines - 1, centerLine + windowSize);
    
    const lines = this.document.lines.slice(startLine, endLine + 1);
    
    return {
      startLine,
      endLine,
      lines,
    };
  }

  /**
   * 工具 3: 显微镜查阅
   */
  async inspectRawContent(lineIndices: number[]): Promise<string> {
    const validIndices = lineIndices.filter(
      i => i >= 0 && i < this.rawLines.length
    );
    
    return validIndices
      .map(i => `[${i}] ${this.rawLines[i]}`)
      .join('\n');
  }

  /**
   * 获取原始内容（不带行号）
   */
  getRawContent(lineIndices: number[]): string {
    const validIndices = lineIndices.filter(
      i => i >= 0 && i < this.rawLines.length
    );
    return validIndices.map(i => this.rawLines[i]).join('\n');
  }

  /**
   * 工具 4: 特征搜索
   */
  async searchPattern(
    pattern: string, 
    range?: [number, number],
    filterType?: LineType
  ): Promise<number[]> {
    const regex = new RegExp(pattern, 'i');
    const startLine = range?.[0] ?? 0;
    const endLine = range?.[1] ?? this.document.totalLines - 1;
    
    const results: number[] = [];
    
    for (let i = startLine; i <= endLine; i++) {
      const node = this.document.lines[i];
      
      // 类型过滤
      if (filterType && node.type !== filterType) {
        continue;
      }
      
      // 正则匹配
      if (regex.test(this.rawLines[i])) {
        results.push(i);
      }
    }
    
    return results;
  }

  /**
   * 获取完整的 ShadowDocument (用于 Agent 状态)
   */
  getShadowDocument(): ShadowDocument {
    return this.document;
  }

  /**
   * 获取原始行内容
   */
  getRawLines(): string[] {
    return this.rawLines;
  }

  /**
   * 根据拆分指令提取内容
   */
  extractChunk(startLine: number, endLine: number, removeNoise: boolean = false): string {
    let lines = this.rawLines.slice(startLine, endLine + 1);
    
    if (removeNoise) {
      const noiseIndices = new Set(
        this.document.lines
          .slice(startLine, endLine + 1)
          .filter(n => n.type === LineType.NOISE)
          .map(n => n.index - startLine)
      );
      lines = lines.filter((_, i) => !noiseIndices.has(i));
    }
    
    return lines.join('\n');
  }
}
