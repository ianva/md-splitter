#!/usr/bin/env bun
/**
 * ShadowDoc CLI - mdsp 命令行工具
 * 用于将 Markdown 文档拆分到指定目录
 */

import { mkdir, writeFile, appendFile } from 'fs/promises';
import { join, resolve, basename } from 'path';
import { parseArgs } from 'util';
import { streamProcessFile } from './agent/document-agent';
import { ShadowDocEngine } from './engine/shadow-doc-engine';
import { SplitInstruction, ProcessedBookArtifact } from './types';

const VERSION = '0.1.0';

const HELP_TEXT = `
mdsp - ShadowDoc Markdown 文档拆分工具

用法:
  mdsp <input-file> [output-dir] [options]

参数:
  <input-file>          要处理的 Markdown 文件路径
  [output-dir]          输出目录 (默认: ./output)，也可用 -o 指定

选项:
  -o, --output <dir>    输出目录 (会覆盖第二个参数)
  -t, --toc <range>     TOC 行号范围，格式: start-end (如 41-62)
  -f, --front <level>   前置内容合并级别 (默认: 1)
                        0 = 不合并，每个部分单独拆分
                        1 = 按类别分组 (title-matter + prelims + toc)
                        2 = 全部合并为 front-matter
  -p, --split-part      将 Part 单独拆分为文件 (默认: 不拆分，仅在章节命名中体现)
  -m, --model <name>    OpenAI 模型名称 (默认: 环境变量 OPENAI_MODEL)
  -q, --quiet           静默模式，只输出错误信息
  -l, --log             调试模式，输出 LLM 交互日志 (结果截断)
  --full-log             调试模式，输出完整的 LLM 交互日志 (不截断)
  -v, --version         显示版本号
  -h, --help            显示帮助信息

环境变量:
  OPENAI_API_KEY        OpenAI API 密钥 (必需)
  OPENAI_MODEL          默认模型名称
  OPENAI_BASE_URL       API 基础 URL (可选)

示例:
  mdsp document.md                      # 输出到 ./output
  mdsp document.md ./chapters           # 输出到 ./chapters
  mdsp document.md -t 41-62             # 指定 TOC 行号范围
  mdsp document.md -f 2                 # 前置内容全部合并
  mdsp document.md ./out -m gpt-4o-mini # 指定输出目录和模型
`;

interface CliOptions {
  input: string;
  output: string;
  model: string;
  quiet: boolean;
  logMode: boolean;
  fullLog: boolean;
  tocRange?: [number, number];
  frontMatterLevel: 0 | 1 | 2;
  splitPart: boolean;
}

type FileLogger = (section: string, payload: unknown) => Promise<void>;

function sanitizeFilename(filename: string) {
  return filename.replace(/[^a-zA-Z0-9._-]/g, '_');
}

function createFileLogger(filePath: string): FileLogger {
  return async (section: string, payload: unknown) => {
    const text = typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2);
    const entry = [
      `### ${section} @ ${new Date().toISOString()}`,
      text,
      ''.padEnd(60, '-'),
      '',
    ].join('\n');
    await appendFile(filePath, entry, 'utf-8');
  };
}

function parseCliArgs(): CliOptions | null {
  try {
    const { values, positionals } = parseArgs({
      args: process.argv.slice(2),
      options: {
        output: { type: 'string', short: 'o' },
        toc: { type: 'string', short: 't' },
        front: { type: 'string', short: 'f', default: '1' },
        'split-part': { type: 'boolean', short: 'p', default: false },
        model: { type: 'string', short: 'm', default: process.env.OPENAI_MODEL || 'gemini-2.5-flash' },
        quiet: { type: 'boolean', short: 'q', default: false },
        log: { type: 'boolean', short: 'l', default: false },
        'full-log': { type: 'boolean', default: false },
        version: { type: 'boolean', short: 'v', default: false },
        help: { type: 'boolean', short: 'h', default: false },
      },
      allowPositionals: true,
    });

    if (values.version) {
      console.log(`mdsp v${VERSION}`);
      return null;
    }

    if (values.help || positionals.length === 0) {
      console.log(HELP_TEXT);
      return null;
    }

    // 确定输出目录：-o 优先，否则用第二个位置参数，最后默认 ./output
    let output = './output';
    if (values.output) {
      output = (values.output as string).trim();
    } else if (positionals.length > 1) {
      output = String(positionals[1]).trim();
    }

    // 解析 TOC 行号范围
    let tocRange: [number, number] | undefined;
    if (values.toc) {
      const match = (values.toc as string).match(/^(\d+)-(\d+)$/);
      if (match) {
        tocRange = [parseInt(match[1], 10), parseInt(match[2], 10)];
      } else {
        console.error('TOC 范围格式错误，应为: start-end (如 41-62)');
        process.exit(1);
      }
    }

    // 解析前置内容合并级别
    const frontLevel = parseInt(values.front as string, 10);
    if (![0, 1, 2].includes(frontLevel)) {
      console.error('前置内容合并级别错误，应为: 0, 1, 或 2');
      process.exit(1);
    }

    return {
      input: String(positionals[0]).trim(),
      output,
      model: values.model as string,
      quiet: values.quiet as boolean,
      tocRange,
      frontMatterLevel: frontLevel as 0 | 1 | 2,
      splitPart: values['split-part'] as boolean,
      logMode: values.log as boolean || values['full-log'] as boolean,
      fullLog: values['full-log'] as boolean,
    };
  } catch (error) {
    console.error('参数解析错误:', (error as Error).message);
    console.log('使用 --help 查看帮助信息');
    process.exit(1);
  }
}

function log(quiet: boolean, ...args: unknown[]) {
  if (!quiet) {
    console.log(...args);
  }
}

function safeJsonStringify(value: unknown) {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    try {
      return JSON.stringify(
        value,
        (_k, v) => {
          if (typeof v === 'bigint') return v.toString();
          return v;
        },
        2
      );
    } catch {
      return String(value);
    }
  }
}

function pickRequestId(headers: unknown): string | undefined {
  if (!headers) return undefined;
  const h = headers as Record<string, unknown>;
  const candidates = ['x-request-id', 'x-requestid', 'request-id', 'x-trace-id'];
  for (const key of candidates) {
    const v = h[key] as unknown;
    if (typeof v === 'string' && v.trim()) return v;
  }
  return undefined;
}

function extractLlmApiError(err: unknown) {
  const e = err as any;

  const status: number | undefined =
    (typeof e?.status === 'number' ? e.status : undefined) ??
    (typeof e?.statusCode === 'number' ? e.statusCode : undefined) ??
    (typeof e?.response?.status === 'number' ? e.response.status : undefined);

  const code: string | undefined =
    (typeof e?.code === 'string' ? e.code : undefined) ??
    (typeof e?.error?.code === 'string' ? e.error.code : undefined) ??
    (typeof e?.response?.data?.error?.code === 'string' ? e.response.data.error.code : undefined);

  const type: string | undefined =
    (typeof e?.type === 'string' ? e.type : undefined) ??
    (typeof e?.error?.type === 'string' ? e.error.type : undefined) ??
    (typeof e?.response?.data?.error?.type === 'string' ? e.response.data.error.type : undefined);

  const message: string =
    (typeof e?.message === 'string' ? e.message : undefined) ??
    (typeof e?.error?.message === 'string' ? e.error.message : undefined) ??
    (typeof e?.response?.data?.error?.message === 'string' ? e.response.data.error.message : undefined) ??
    String(err);

  const headers: Record<string, unknown> | undefined =
    (e?.headers && typeof e.headers === 'object' ? e.headers : undefined) ??
    (e?.response?.headers && typeof e.response.headers === 'object' ? e.response.headers : undefined);

  const requestId: string | undefined = pickRequestId(headers);

  const responseBody: unknown =
    e?.response?.data ??
    e?.data ??
    e?.body ??
    e?.error;

  const cause = e?.cause;

  return {
    name: typeof e?.name === 'string' ? e.name : undefined,
    message,
    status,
    code,
    type,
    requestId,
    responseBody,
    cause,
    stack: typeof e?.stack === 'string' ? e.stack : undefined,
  };
}

async function outputSplitFiles(
  engine: ShadowDocEngine,
  instructions: SplitInstruction[],
  metadata: Partial<ProcessedBookArtifact['metadata']>,
  outputDir: string,
  quiet: boolean
) {
  await mkdir(outputDir, { recursive: true });
  
  // 根据文件数量决定序列号位数
  const padLength = String(instructions.length - 1).length;
  const formatSeq = (i: number) => String(i).padStart(padLength, '0');
  
  // 输出元数据文件
  const metaContent = {
    ...metadata,
    chapters: instructions.map((inst, index) => ({
      id: inst.id,
      filename: `${formatSeq(index)}_${inst.id}.md`,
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
  log(quiet, `📄 meta.json`);
  
  // 输出每个章节文件
  for (let i = 0; i < instructions.length; i++) {
    const inst = instructions[i];
    const content = engine.extractChunk(
      inst.startLine,
      inst.endLine,
      inst.cleaningRules?.removeNoiseLines ?? true
    );
    
    const filename = `${formatSeq(i)}_${inst.id}.md`;
    await writeFile(join(outputDir, filename), content, 'utf-8');
    log(quiet, `📄 ${filename}`);
  }
}

async function main() {
  const options = parseCliArgs();
  if (!options) {
    process.exit(0);
  }

  const { input, output, model, quiet, tocRange, frontMatterLevel, splitPart, logMode, fullLog } = options;
  const inputPath = resolve(input);
  const outputDir = resolve(output);
  let fileLogger: FileLogger | null = null;

  // 检查 API Key
  if (!process.env.OPENAI_API_KEY) {
    console.error('❌ 错误: 未设置 OPENAI_API_KEY 环境变量');
    process.exit(1);
  }

  log(quiet, `📖 输入文件: ${inputPath}`);
  log(quiet, `📁 输出目录: ${outputDir}`);
  log(quiet, `🤖 使用模型: ${model}`);
  log(quiet, `📋 前置合并: level ${frontMatterLevel}`);
  log(quiet, `📦 Part 拆分: ${splitPart ? '是' : '否'}`);
  if (tocRange) {
    log(quiet, `📑 TOC 范围: 行 ${tocRange[0]}-${tocRange[1]}`);
  }
  if (logMode) {
    log(quiet, `🔍 调试模式: 开启`);
  }
  if (fullLog) {
    const tmpDir = resolve('./tmp');
    await mkdir(tmpDir, { recursive: true });
    const logFilePath = join(
      tmpDir,
      `${sanitizeFilename(basename(inputPath, '.md'))}_${Date.now()}.log`
    );
    await writeFile(logFilePath, '', 'utf-8');
    fileLogger = createFileLogger(logFilePath);
    log(quiet, `🗂️ 完整日志输出: ${logFilePath}`);
  }
  log(quiet, '');

  const collectedInstructions: SplitInstruction[] = [];
  let collectedMetadata: Partial<ProcessedBookArtifact['metadata']> = {};
  let engine: ShadowDocEngine | null = null;
  let pendingInstructionsFromTool = false;

  const userPrompt = '请分析这个文档的结构，识别书名、作者，并为每个章节创建拆分指令。';
  
  if (logMode) {
    console.log('\n📝 [用户提示词]');
    console.log('─'.repeat(60));
    console.log(userPrompt);
    console.log('─'.repeat(60));
  }
  if (fileLogger) {
    await fileLogger('USER_PROMPT', userPrompt);
  }

  try {
    const stream = streamProcessFile(inputPath, {
      modelName: model,
      tocRange,
      frontMatterLevel,
      splitPart,
      userPrompt,
    });

    for await (const event of stream) {
      switch (event.type) {
        case 'engine':
          engine = event.content as ShadowDocEngine;
          break;
        case 'system_prompt': {
          if (logMode) {
            const prompt = event.content as string;
            console.log('\n🤖 [系统提示词]');
            console.log('═'.repeat(60));
            console.log(prompt);
            console.log('═'.repeat(60));
          }
          if (fileLogger) {
    const prompt = event.content as string;
    await fileLogger('SYSTEM_PROMPT', prompt);
  }
          break;
        }
        case 'message': {
          if (logMode) {
            const msg = event.content as {
              type: string;
              id?: string;
              content: unknown;
              tool_calls?: Array<{ id?: string; name: string; args: unknown }>;
              response_metadata?: unknown;
              usage_metadata?: unknown;
              additional_kwargs?: unknown;
              input_messages?: Array<{
                type: string;
                id?: string;
                content: unknown;
                additional_kwargs?: unknown;
              }>;
            };
            
            if (msg.input_messages?.length) {
              console.log('\n📨 [LLM 输入]');
              console.log('═'.repeat(60));
              const inputStr = JSON.stringify(msg.input_messages, null, 2);
              if (fullLog || inputStr.length <= 2000) {
                console.log(inputStr);
              } else {
                console.log(inputStr.slice(0, 2000));
                console.log('... (输入已截断，使用 --full-log 查看完整内容)');
              }
              console.log('═'.repeat(60));
            }
            
            const jsonStr = JSON.stringify(msg, null, 2);
            console.log('\n📤 [LLM 响应]');
            console.log('─'.repeat(60));
            if (fullLog || jsonStr.length <= 2000) {
              console.log(jsonStr);
            } else {
              console.log(jsonStr.slice(0, 2000));
              console.log('... (结果已截断，使用 --full-log 查看完整内容)');
            }
            console.log('─'.repeat(60));
          }
          if (fileLogger) {
            const msg = event.content as Record<string, unknown>;
            if (msg.input_messages) {
              await fileLogger('LLM_INPUT', msg.input_messages);
            }
            await fileLogger('LLM_RESPONSE', msg);
          }
          break;
        }
        case 'tool_call': {
          const call = event.content as { name: string; args: Record<string, unknown> };
          log(quiet, `🔧 ${call.name}`);
          
          if (logMode) {
            console.log('\n📥 [工具调用]', call.name);
            console.log('─'.repeat(60));
            console.log(JSON.stringify(call.args, null, 2));
            console.log('─'.repeat(60));
          }
          if (fileLogger) {
            await fileLogger(`TOOL_CALL:${call.name}`, call.args);
          }
          
          if (call.name === 'create_split_instructions') {
            // LLM 输出字段: id, startLine, endLine, chapterTitle, chapterLevel, breadcrumb?, removeNoise?
            // 从 tool_result 获取工具最终映射后的 SplitInstruction 列表
            const args = call.args as {
              instructions: Array<{
                id: string;
                startLine: number;
                endLine: number;
                chapterTitle: string;
                chapterLevel: number;
                breadcrumb?: string[] | null;
                removeNoise?: boolean | null;
              }>;
            };
            pendingInstructionsFromTool = true;
            log(quiet, `   📝 ${args.instructions.length} 个拆分指令`);
          }
          
          if (call.name === 'record_metadata') {
            const args = call.args as { title?: string; authors?: string[] };
            if (args.title) collectedMetadata.title = args.title;
            if (args.authors) collectedMetadata.authors = args.authors;
          }
          break;
        }
        case 'tool_result': {
          const result = event.content as string;
          const parsed = JSON.parse(result);
          
          if (logMode) {
            console.log('\n📋 [工具结果]');
            console.log('─'.repeat(60));
            const jsonStr = JSON.stringify(parsed, null, 2);
            if (fullLog || jsonStr.length <= 2000) {
              console.log(jsonStr);
            } else {
              console.log(jsonStr.slice(0, 2000));
              console.log('... (结果已截断，使用 --full-log 查看完整内容)');
            }
            console.log('─'.repeat(60));
          }
          if (fileLogger) {
            await fileLogger('TOOL_RESULT', parsed);
          }
          
          // 从 tool_result 中提取完整的拆分指令
          if (pendingInstructionsFromTool && parsed.status === 'instructions_created') {
            for (const inst of parsed.instructions as SplitInstruction[]) {
              collectedInstructions.push({
                ...inst,
                context: {
                  ...inst.context,
                  bookTitle: collectedMetadata.title || '',
                },
              });
            }
            pendingInstructionsFromTool = false;
          }
          break;
        }
      }
    }

    if (collectedInstructions.length > 0 && engine) {
      log(quiet, '');
      log(quiet, `📁 输出到 ${outputDir}:`);
      await outputSplitFiles(
        engine,
        collectedInstructions,
        collectedMetadata,
        outputDir,
        quiet
      );
      log(quiet, '');
      log(quiet, `✅ 完成! 共 ${collectedInstructions.length} 个文件`);
    } else {
      console.error('❌ 未生成拆分指令');
      process.exit(1);
    }
  } catch (error) {
    const err = error as Error;
    const details = extractLlmApiError(error);
    console.error('❌ 处理失败:', details.message);
    if (details.status != null || details.code || details.type || details.requestId || details.responseBody != null) {
      console.error('🔴 [LLM API 错误信息]');
      console.error('═'.repeat(60));
      if (details.status != null) console.error('HTTP Status:', details.status);
      if (details.code) console.error('Code:', details.code);
      if (details.type) console.error('Type:', details.type);
      if (details.requestId) console.error('RequestId:', details.requestId);
      if (details.responseBody != null) {
        console.error('Response:');
        console.error(safeJsonStringify(details.responseBody));
      }
      console.error('═'.repeat(60));
    }
    if (logMode) {
      console.error('\n🔴 [错误详情]');
      console.error('═'.repeat(60));
      console.error(details.stack || err);
      if (details.cause) {
        console.error('\n原因:', details.cause);
      }
      console.error('═'.repeat(60));
    }
    if (fileLogger) {
      await fileLogger('ERROR', details);
    }
    process.exit(1);
  }
}

main();
