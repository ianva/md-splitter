/**
 * ShadowDoc Engine - 主入口
 * 让 LLM 以极低成本处理大型 Markdown 文档的智能引擎
 */

// 导出类型
export * from './types';

// 导出核心引擎
export { ShadowDocEngine } from './engine/shadow-doc-engine';

// 导出工具
export { createShadowDocTools, TOOL_NAMES } from './tools/shadow-doc-tools';

// 导出 Agent
export { 
  createDocumentAgent, 
  processDocument, 
  streamProcessDocument,
  processFile,
  streamProcessFile,
  type ProcessOptions,
} from './agent/document-agent';
