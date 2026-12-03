export const MAX_TOKENS_PER_CHUNK: number;
export class RaiError extends Error { code: string; rawMessage: string; }
export type RaiEvent = { type: string; [k: string]: unknown };
export function version(): string;
export function devices(): Record<string, unknown>;
export class PipelineContext {
  call(op: string, args?: Record<string, unknown>): any;
  task(task: string, request?: Record<string, unknown>): Record<string, any>;
  hidden(template?: string | null, request?: Record<string, unknown>, pooling?: 'last' | 'mean'): number[];
  head(head: string, input: number[]): number[];
  generate(template?: string | null, request?: Record<string, unknown>): Record<string, any>;
  logprob(target: string, template?: string | null, request?: Record<string, unknown>): { logprob: number; tokens: number };
  config(): any;
  emit(event: Record<string, unknown>): boolean;
}
export class Engine {
  constructor(config?: Record<string, unknown>);
  close(): void;
  loadModel(name: string, path: string, options?: Record<string, unknown> | null): Record<string, any>;
  unloadModel(name: string): void;
  renameModel(from: string, to: string): void;
  info(): Record<string, any>;
  registerPipeline(name: string, fn: (ctx: PipelineContext, request: Record<string, any>) => unknown): void;
  unregisterPipeline(name: string): void;
  run(task: string, request?: Record<string, unknown>, onEvent?: ((ev: RaiEvent) => boolean | void) | null): Promise<Record<string, any>>;
  stream(task: string, request?: Record<string, unknown>): AsyncGenerator<RaiEvent>;
}
export function initModel(path: string, preset?: string, seed?: number): Record<string, any>;
export function convert(src: string, dst: string, dtype?: string): Record<string, any>;
export function inspect(path: string): Record<string, any>;
