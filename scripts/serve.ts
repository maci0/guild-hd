// Static server for the asset browser: serves the project root on 127.0.0.1 with HTTP Range support
// (Python's http.server has none, so browsers cannot seek in the movies).
// Usage: bun scripts/serve.ts [port]   then open http://127.0.0.1:<port>/browser/
import { existsSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";

const DEFAULT_PORT = 8000;

function projectRoot(): string {
  for (let dir = import.meta.dir; dir !== dirname(dir); dir = dirname(dir)) {
    if (existsSync(join(dir, "pyproject.toml"))) return dir;
  }
  throw new Error("pyproject.toml not found above scripts/");
}

const root = projectRoot();
const port = Number(Bun.argv[2] ?? DEFAULT_PORT);
if (!Number.isInteger(port) || port <= 0 || port > 65535) throw new Error(`bad port: ${Bun.argv[2]}`);

Bun.serve({
  hostname: "127.0.0.1",
  port,
  async fetch(req) {
    const rel = decodeURIComponent(new URL(req.url).pathname);
    const path = resolve(root, `.${rel.endsWith("/") ? `${rel}index.html` : rel}`);
    if (path !== root && !path.startsWith(root + sep)) return new Response("forbidden", { status: 403 });
    const file = Bun.file(path);
    if (!(await file.exists())) return new Response("not found", { status: 404 });
    return new Response(file); // Bun answers Range requests on file bodies with 206
  },
});
console.log(`serving ${root} on http://127.0.0.1:${port}/browser/`);
