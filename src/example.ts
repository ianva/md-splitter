/**
 * ShadowDoc Engine 使用示例
 */

import { mkdir, writeFile, readFile } from 'fs/promises';
import { join } from 'path';
import { ShadowDocEngine } from './engine/shadow-doc-engine';
import { createShadowDocTools } from './tools/shadow-doc-tools';
import { processDocument, streamProcessDocument, streamProcessFile } from './agent/document-agent';
import { SplitInstruction, ProcessedBookArtifact } from './types';

// 默认示例文件路径
const DEFAULT_INPUT_FILE = 'examples/full.md';

// 从命令行参数或默认路径获取输入文件
const inputFile = process.argv[2] || DEFAULT_INPUT_FILE;

/**
 * 示例 1: 基础引擎使用
 */
async function basicEngineExample() {
  console.log('=== 示例 1: 基础引擎使用 ===\n');
  console.log(`输入文件: ${inputFile}\n`);
  
  const engine = await ShadowDocEngine.fromFile(inputFile);
  
  // 获取文档骨架
  const skeleton = await engine.getDocumentSkeleton();
  console.log('文档骨架:');
  console.log(`- 总行数: ${skeleton.totalLines}`);
  console.log(`- 预估 Token: ${skeleton.estimatedTotalTokens}`);
  console.log(`- 标题数量: ${skeleton.structure.length}`);
  console.log('\n标题结构:');
  skeleton.structure.forEach(node => {
    const indent = '  '.repeat(node.indentLevel - 1);
    console.log(`${indent}[L${node.index}] H${node.indentLevel}: ${node.preview}`);
  });
  
  // 影子扫描
  console.log('\n\n影子扫描 (第10行周围):');
  const window = await engine.scanShadowWindow(10, 5);
  window.lines.forEach(node => {
    console.log(`L${node.index}: [${node.type}] ${node.preview}`);
  });
  
  // 特征搜索
  console.log('\n\n搜索 "人工智能":');
  const searchResults = await engine.searchPattern('人工智能');
  console.log(`找到 ${searchResults.length} 处匹配: 行 ${searchResults.join(', ')}`);
  
  // 查看原始内容
  console.log('\n\n查看原始内容 (前5个匹配行):');
  const rawContent = await engine.inspectRawContent(searchResults.slice(0, 5));
  console.log(rawContent);
}

/**
 * 示例 2: 工具集使用
 */
async function toolsExample() {
  console.log('\n\n=== 示例 2: 工具集使用 ===\n');
  
  const engine = await ShadowDocEngine.fromFile(inputFile);
  const tools = createShadowDocTools(engine);
  
  console.log('可用工具:');
  tools.forEach(tool => {
    console.log(`- ${tool.name}: ${tool.description.slice(0, 50)}...`);
  });
}

/**
 * 将拆分结果输出到文件
 */
async function outputSplitFiles(
  engine: ShadowDocEngine,
  instructions: SplitInstruction[],
  metadata: Partial<ProcessedBookArtifact['metadata']>,
  outputDir: string
) {
  // 创建输出目录
  await mkdir(outputDir, { recursive: true });
  
  // 输出元数据文件
  const metaContent = {
    ...metadata,
    chapters: instructions.map((inst, index) => {
      const seq = String(index).padStart(2, '0');
      return {
        id: inst.id,
        filename: `${seq}_${inst.id}.md`,
        title: inst.context.chapterTitle,
        level: inst.context.chapterLevel,
        breadcrumb: inst.context.breadcrumb,
        lineRange: [inst.startLine, inst.endLine],
      };
    }),
  };
  await writeFile(
    join(outputDir, 'meta.json'),
    JSON.stringify(metaContent, null, 2),
    'utf-8'
  );
  console.log(`📄 已生成: meta.json`);
  
  // 输出每个章节文件
  for (let i = 0; i < instructions.length; i++) {
    const inst = instructions[i];
    const seq = String(i).padStart(2, '0');
    const content = engine.extractChunk(
      inst.startLine,
      inst.endLine,
      inst.cleaningRules?.removeNoiseLines ?? true
    );
    
    // 构建带上下文的内容
    const header = [
      `<!-- ShadowDoc Metadata`,
      `title: ${metadata.title || 'Unknown'}`,
      `chapter: ${inst.context.chapterTitle}`,
      `level: ${inst.context.chapterLevel}`,
      `breadcrumb: ${inst.context.breadcrumb.join(' > ')}`,
      `lines: ${inst.startLine}-${inst.endLine}`,
      `-->`,
      '',
    ].join('\n');
    
    const filename = `${seq}_${inst.id}.md`;
    await writeFile(join(outputDir, filename), header + content, 'utf-8');
    console.log(`📄 已生成: ${filename}`);
  }
}

/**
 * 示例 3: Agent 处理 (需要 OpenAI API Key)
 */
async function agentExample() {
  console.log('\n\n=== 示例 3: Agent 处理 ===\n');
  
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    console.log('跳过 Agent 示例 (未设置 OPENAI_API_KEY)');
    console.log('请设置环境变量: export OPENAI_API_KEY=your-api-key');
    return;
  }
  
  console.log('开始处理文档...\n');
  
  const collectedInstructions: SplitInstruction[] = [];
  let collectedMetadata: Partial<ProcessedBookArtifact['metadata']> = {};
  let engine: ShadowDocEngine | null = null;
  
  try {
    // 使用流式处理文件
    const stream = streamProcessFile(inputFile, {
      modelName: process.env.OPENAI_MODEL,
      userPrompt: '请分析这个文档的结构，识别书名、作者，并为每个章节创建拆分指令。',
    });
    
    for await (const event of stream) {
      switch (event.type) {
        case 'engine':
          // 获取引擎实例
          engine = event.content as ShadowDocEngine;
          break;
        case 'tool_call': {
          const call = event.content as { name: string; args: Record<string, unknown> };
          console.log(`🔧 调用工具: ${call.name}`);
          
          // 收集批量拆分指令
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
              collectedInstructions.push({
                id: inst.id,
                startLine: inst.startLine,
                endLine: inst.endLine,
                context: {
                  bookTitle: collectedMetadata.title || '',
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
            console.log(`   📝 创建了 ${args.instructions.length} 个拆分指令`);
          }
          
          // 收集元数据
          if (call.name === 'record_metadata') {
            const args = call.args as { title?: string; authors?: string[] };
            if (args.title) collectedMetadata.title = args.title;
            if (args.authors) collectedMetadata.authors = args.authors;
          }
          break;
        }
        case 'tool_result':
          console.log(`📋 工具结果: ${String(event.content).slice(0, 100)}...`);
          break;
        case 'message':
          console.log(`💬 Agent: ${event.content}`);
          break;
        case 'complete':
          console.log('\n✅ 处理完成!');
          break;
      }
    }
    
    // 输出拆分文件
    if (collectedInstructions.length > 0 && engine) {
      console.log('\n📁 输出拆分文件到 output 目录...\n');
      await outputSplitFiles(
        engine,
        collectedInstructions,
        collectedMetadata,
        join(process.cwd(), 'output')
      );
      console.log(`\n✅ 共输出 ${collectedInstructions.length} 个章节文件`);
    }
  } catch (error) {
    console.error('Agent 处理出错:', error);
  }
}

/**
 * 示例 4: 完整处理流程
 */
async function fullProcessExample() {
  console.log('\n\n=== 示例 4: 完整处理流程 ===\n');
  
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    console.log('跳过完整处理示例 (未设置 OPENAI_API_KEY)');
    return;
  }
  
  try {
    const markdownContent = await readFile(inputFile, 'utf-8');
    const result = await processDocument(markdownContent, {
      modelName: process.env.OPENAI_MODEL,
    });
    
    console.log('提取的元数据:', result.metadata);
    console.log('\n拆分指令数量:', result.splitInstructions.length);
    
    result.splitInstructions.forEach((instruction, i) => {
      console.log(`\n拆分 ${i + 1}:`);
      console.log(`  ID: ${instruction.id}`);
      console.log(`  范围: 行 ${instruction.startLine} - ${instruction.endLine}`);
      console.log(`  标题: ${instruction.context.chapterTitle}`);
    });
  } catch (error) {
    console.error('处理出错:', error);
  }
}

// 运行示例
async function main() {
  try {
    await basicEngineExample();
    await toolsExample();
    await agentExample();
    await fullProcessExample();
  } catch (error) {
    console.error('示例运行出错:', error);
  }
}

main();
