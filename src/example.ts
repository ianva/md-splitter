/**
 * ShadowDoc Engine 使用示例
 */

import { mkdir, writeFile } from 'fs/promises';
import { join } from 'path';
import { ShadowDocEngine } from './engine/shadow-doc-engine';
import { createShadowDocTools } from './tools/shadow-doc-tools';
import { processDocument, streamProcessDocument } from './agent/document-agent';
import { SplitInstruction, ProcessedBookArtifact } from './types';

// 示例 Markdown 文档
const sampleMarkdown = `# 人工智能导论

作者：张三、李四

## 目录

第一章 人工智能概述 .......... 1
第二章 机器学习基础 .......... 15
第三章 深度学习 .......... 45

---

Page 1

## 第一章 人工智能概述

### 1.1 什么是人工智能

人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，
它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。

该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。

### 1.2 人工智能的历史

人工智能的概念最早由约翰·麦卡锡在1956年的达特茅斯会议上提出。

- 1950年：图灵测试提出
- 1956年：达特茅斯会议
- 1997年：深蓝击败卡斯帕罗夫
- 2016年：AlphaGo 击败李世石

---

Page 15

## 第二章 机器学习基础

### 2.1 机器学习概述

机器学习是人工智能的一个重要分支，它使计算机能够从数据中学习，
而无需进行明确的编程。

\`\`\`python
# 简单的线性回归示例
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

model = LinearRegression()
model.fit(X, y)
\`\`\`

### 2.2 监督学习与非监督学习

| 类型 | 特点 | 应用场景 |
|------|------|----------|
| 监督学习 | 有标签数据 | 分类、回归 |
| 非监督学习 | 无标签数据 | 聚类、降维 |

---

Page 45

## 第三章 深度学习

### 3.1 神经网络基础

深度学习是机器学习的一个子集，它使用多层神经网络来学习数据的表示。

![神经网络结构](./images/neural-network.png)

### 3.2 常见的深度学习架构

1. 卷积神经网络 (CNN)
2. 循环神经网络 (RNN)
3. Transformer
4. 生成对抗网络 (GAN)

## 参考文献

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
2. Russell, S., & Norvig, P. (2020). Artificial Intelligence: A Modern Approach.
`;

/**
 * 示例 1: 基础引擎使用
 */
async function basicEngineExample() {
  console.log('=== 示例 1: 基础引擎使用 ===\n');
  
  const engine = new ShadowDocEngine('sample-doc', sampleMarkdown);
  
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
  
  const engine = new ShadowDocEngine('sample-doc', sampleMarkdown);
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
    chapters: instructions.map(inst => ({
      id: inst.id,
      filename: `${inst.id}.md`,
      title: inst.context.chapterTitle,
      level: inst.context.chapterLevel,
      breadcrumb: inst.context.breadcrumb,
      lineRange: [inst.startLine, inst.endLine],
    })),
  };
  await writeFile(
    join(outputDir, 'meta.json'),
    JSON.stringify(metaContent, null, 2),
    'utf-8'
  );
  console.log(`📄 已生成: meta.json`);
  
  // 输出每个章节文件
  for (const inst of instructions) {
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
    
    const filename = `${inst.id}.md`;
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
  
  // 创建引擎实例用于后续提取内容
  const engine = new ShadowDocEngine('sample-doc', sampleMarkdown);
  const collectedInstructions: SplitInstruction[] = [];
  let collectedMetadata: Partial<ProcessedBookArtifact['metadata']> = {};
  
  try {
    // 使用流式处理
    const stream = streamProcessDocument(sampleMarkdown, {
      modelName: process.env.OPENAI_MODEL,
      userPrompt: '请分析这个文档的结构，识别书名、作者，并为每个章节创建拆分指令。',
    });
    
    for await (const event of stream) {
      switch (event.type) {
        case 'tool_call': {
          const call = event.content as { name: string; args: Record<string, unknown> };
          console.log(`🔧 调用工具: ${call.name}`);
          
          // 收集拆分指令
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
            collectedInstructions.push({
              id: args.id,
              startLine: args.startLine,
              endLine: args.endLine,
              context: {
                bookTitle: collectedMetadata.title || '',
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
    if (collectedInstructions.length > 0) {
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
    const result = await processDocument(sampleMarkdown, {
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
