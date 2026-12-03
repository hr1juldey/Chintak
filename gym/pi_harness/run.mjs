// Pi Durable harness runner for the Chintak gym — the REAL pi-agent-core durable
// AgentHarness (0.99.2 line), isolated to this directory. Nothing global, no ~/.pi.
//
// Usage: node run.mjs <job.json>
//   job.json = { sessionDir, sessionId, cwd, model, baseUrl, systemPrompt, task, tools?,
//                contextWindow?, maxTokens?, timeoutMs? }
// Emits JSONL events on stdout: {type:"event",...} per harness event, then one
// {type:"result", ...} line. Non-zero exit on failure. Session is SQLite-durable:
// re-running with the same sessionId after a crash RESUMES the open operation.
import { readFileSync } from "node:fs";
import { AgentHarness, createReadTool, createEditTool, createWriteTool, createBashTool } from "@earendil-works/pi-agent-core";
import { NodeExecutionEnv } from "@earendil-works/pi-agent-core/node";
import { BACKGROUND_CONTEXT } from "@earendil-works/pi-agent-core/harness/context";
import { SqliteSessionRepo, createNodeSqliteFactory } from "@earendil-works/pi-session-backend-sqlite-node";
import { createModels, createProvider } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";

const job = JSON.parse(readFileSync(process.argv[2], "utf8"));
const ctx = BACKGROUND_CONTEXT;
const emit = (o) => process.stdout.write(JSON.stringify(o) + "\n");

const apiFactory = openAICompletionsApi;

// ---- rate limit: at most job.rps model requests per second (serial here; turns are sequential anyway)
const RPS = Number(job.rps ?? 4);
let lastCall = 0;
const rateGate = async () => { const wait = lastCall + 1000 / RPS - Date.now(); if (wait > 0) await new Promise((r) => setTimeout(r, wait)); lastCall = Date.now(); };
const rawApi = apiFactory();
const api = new Proxy(rawApi, { get(t, p) {
  const v = t[p];
  if (p === "stream" || p === "streamSimple") return async (...a) => { await rateGate(); return v.apply(t, a); };
  return typeof v === "function" ? v.bind(t) : v;
} });

// ---- model: Ollama's OpenAI-compatible endpoint
const modelId = job.model;
const provider = createProvider({
  id: "ollama",
  name: "Ollama (local)",
  baseUrl: job.baseUrl ?? "http://127.0.0.1:11434/v1",
  auth: { apiKey: { name: "gym", resolve: async () => ({ auth: { apiKey: process.env.GYM_API_KEY ?? "ollama" }, source: "gym" }) } },
  api: api,
  models: [{
    id: modelId, name: modelId, api: "openai-completions", provider: "ollama",
    baseUrl: job.baseUrl ?? "http://127.0.0.1:11434/v1",
    input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    reasoning: true, contextWindow: job.contextWindow ?? 32768, maxTokens: job.maxTokens ?? 4096,
  }],
});
const models = createModels();
models.setProvider(provider);
const model = models.getModel("ollama", modelId);
if (!model) { emit({ type: "error", stage: "model", message: "model not registered: " + modelId }); process.exit(2); }

// ---- durable session (SQLite, one file per session under the gym directory)
const repo = new SqliteSessionRepo({ directory: job.sessionDir, databaseFactory: createNodeSqliteFactory() });
let session;
const existing = await repo.list(undefined, ctx).catch(() => []);
const meta = existing.find((m) => m.id === job.sessionId);
session = meta ? await repo.open(meta, ctx) : await repo.create({ id: job.sessionId }, ctx);

// ---- tools: exactly Pi's four, bound to the episode workspace
const env = new NodeExecutionEnv({ cwd: job.cwd });
const toolContext = { env };
const wanted = job.tools ?? ["read", "edit", "bash", "write"];
const tools = {
  read: createReadTool(),
  edit: createEditTool(),
  bash: createBashTool(),
  write: createWriteTool(),
};
const activeTools = wanted.filter((n) => tools[n]).map((n) => tools[n]);

// ---- harness: no skills, no templates, no extensions, no compaction, our prompt
const { harness, open } = await AgentHarness.create({
  session, models, model,
  tools: activeTools,
  activeToolNames: wanted,
  toolContext,
  systemPrompt: job.systemPrompt,
  compaction: { enabled: false, reserveTokens: 0, keepRecentTokens: 0 },
  retry: { enabled: false, maxRetries: 0, baseDelayMs: 0 },
  toolExecution: "sequential",
}, ctx);

const keep = new Set(["run_start", "run_resume", "run_end", "turn_start", "turn_end", "tool_start", "tool_end", "message_end", "fault", "retry_scheduled", "handler_error"]);
const t0 = Date.now();
let turns = 0, toolCalls = [];
harness.events.on("turn_end", (e) => { turns++; emit({ type: "event", t: Date.now() - t0, kind: "turn_end", toolResults: e.toolResults?.map((r) => ({ name: r.toolName, isError: !!r.isError })) }); });
harness.events.on("tool_start", (e) => { toolCalls.push(e.toolName); emit({ type: "event", t: Date.now() - t0, kind: "tool_start", tool: e.toolName, args: JSON.parse(JSON.stringify(e.args ?? {})) }); });
harness.events.on("tool_end", (e) => { const text = (e.result?.content ?? []).map((c) => c.text ?? "").join("\n"); emit({ type: "event", t: Date.now() - t0, kind: "tool_end", tool: e.toolName, isError: !!e.isError, text: text.slice(-1500) }); });
harness.events.on("message_end", (e) => {
  if (e.message?.role !== "assistant") return;
  const u = e.message.usage ?? {};
  emit({ type: "event", t: Date.now() - t0, kind: "usage", input: u.input ?? 0, output: u.output ?? 0, reasoning: u.reasoning ?? 0, cacheRead: u.cacheRead ?? 0, cacheWrite: u.cacheWrite ?? 0, total: u.totalTokens ?? 0, cost: u.cost ?? null });
  if (!e.message.toolCalls?.length) emit({ type: "event", t: Date.now() - t0, kind: "assistant_text", text: (e.message.content ?? []).map((c) => c.text ?? "").join("") });
});
harness.events.on("fault", (e) => emit({ type: "event", t: Date.now() - t0, kind: "fault", code: e.code, message: e.message }));
harness.events.on("handler_error", (e) => emit({ type: "event", t: Date.now() - t0, kind: "handler_error", error: e.error }));

// deadline: abort the operation if the job exceeds timeoutMs
const timer = setTimeout(async () => { emit({ type: "event", t: Date.now() - t0, kind: "timeout", timeoutMs: job.timeoutMs }); try { const lane = await harness.lane("main", ctx); await lane.abort(ctx); } catch {} }, job.timeoutMs ?? 20 * 60 * 1000);

const lane = await harness.lane("main", ctx);
let result;
if (open && open.length) {                     // durable: a crashed/interrupted run resumes
  emit({ type: "event", t: Date.now() - t0, kind: "resume_open", operations: open.map((o) => o.operationId) });
  result = await lane.resume(ctx);
} else {
  result = await lane.prompt(job.task, undefined, ctx);
}
clearTimeout(timer);
const ok = result && result.ok;
const out = ok ? result.value : undefined;
emit({ type: "result", ok: !!ok, error: ok ? undefined : String(result?.error?.constructor?.name ?? result?.error), turns, toolCalls, secs: (Date.now() - t0) / 1000, operationId: out?.operationId, status: out?.status });
await harness.close(ctx);
await session.close(ctx);
await repo.close(ctx);
process.exit(ok ? 0 : 1);
