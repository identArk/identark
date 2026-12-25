/**
 * Static build of the IdentArk docs (docs.identark.io) for Cloudflare Pages.
 *
 * Besides the HTML pages this writes everything search engines and AI
 * assistants need to find, trust and cite the docs:
 *   - canonical, Open Graph, Twitter and JSON-LD tags on every page
 *   - sitemap.xml (lastmod from git), robots.txt
 *   - llms.txt (index) and llms-full.txt (every page as Markdown), plus a
 *     Markdown copy of each page at /<page>.md for coding assistants
 *   - a real 404.html, so unknown URLs stop returning the homepage with a 200
 *   - api-reference/openapi.json, the spec the endpoint list is built from
 *   - _headers that keep the pages.dev mirror out of search results
 */
import { execFileSync } from "node:child_process";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { marked } from "marked";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const output = join(root, "site");
const config = JSON.parse(await readFile(join(root, "docs.json"), "utf8"));
const SITE = "https://docs.identark.io";
const MAIN_SITE = "https://identark.io";
const OG_IMAGE = `${SITE}/images/og.png`;

function pageUrl(page) {
  return page === "introduction" ? "/" : `/${page}/`;
}

function titleFromPage(page) {
  return page.split("/").at(-1).replace(/-/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function pagesFromNavigation() {
  return config.navigation.tabs.flatMap((tab) =>
    tab.groups.flatMap((group) => (group.pages ?? []).map((page) => ({ ...group, page }))),
  );
}

function parseDocument(source) {
  const match = source.match(/^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$/);
  if (!match) return { title: "IdentArk", description: "", body: source };
  const title = match[1].match(/^title:\s*["']?(.*?)["']?\s*$/m)?.[1] ?? "IdentArk";
  const description = (match[1].match(/^description:\s*["']?(.*?)["']?\s*$/m)?.[1] ?? "").replace(/\\"/g, '"');
  return { title, description, body: match[2] };
}

// Last change to a page's source, from git. Omitted (not guessed) if git or
// history is unavailable: a lastmod that is always "today" gets ignored.
function gitDate(file) {
  try {
    const out = execFileSync("git", ["log", "-1", "--format=%cs", "--", file], {
      cwd: root,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    return /^\d{4}-\d{2}-\d{2}$/.test(out) ? out : null;
  } catch {
    return null;
  }
}

// Mintlify MDX → plain Markdown, for llms-full.txt and the per-page .md copies.
function mdxToMarkdown(source) {
  return source
    .replace(/<\/?CodeGroup[^>]*>\n?/g, "")
    .replace(/<\/?CardGroup[^>]*>\n?/g, "")
    .replace(/<Card\s+title="([^"]+)"[^>]*href="([^"]+)"[^>]*>\s*([\s\S]*?)\s*<\/Card>/g, "- [$1]($2): $3")
    .replace(/<Card\s+title="([^"]+)"[^>]*>\s*([\s\S]*?)\s*<\/Card>/g, "- **$1**: $2")
    .replace(/<(Note|Tip|Info|Warning)>\s*/g, (_, kind) => `> **${kind}:** `)
    .replace(/\s*<\/(Note|Tip|Info|Warning)>/g, "")
    .replace(/<\/?Steps>\n?/g, "")
    .replace(/<Step\s+title="([^"]+)"[^>]*>/g, "### $1")
    .replace(/<\/Step>\n?/g, "")
    .replace(/<ParamField\s+([^>]*)\/>/g, (_, a) => `- \`${a.match(/name="([^"]+)"/)?.[1] ?? "parameter"}\`${a.match(/type="([^"]+)"/)?.[1] ? ` (${a.match(/type="([^"]+)"/)[1]})` : ""}`)
    .replace(/\]\((\/[^)\s]*)\)/g, (_, path) => `](${SITE}${path})`)
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" })[character]);
}

function transformMintlifyMdx(source) {
  return source
    .replace(/<CodeGroup[^>]*>/g, "")
    .replace(/<\/CodeGroup>/g, "")
    .replace(/<CardGroup[^>]*>/g, '<div class="card-grid">')
    .replace(/<\/CardGroup>/g, "</div>")
    .replace(/<Card\s+title="([^"]+)"[^>]*href="([^"]+)"[^>]*>/g, '<a class="card" href="$2"><h3>$1</h3>')
    .replace(/<Card\s+title="([^"]+)"[^>]*>/g, '<section class="card"><h3>$1</h3>')
    .replace(/<\/Card>/g, "</a>")
    .replace(/<(Note|Tip|Info|Warning)>/g, (_, kind) => `<aside class="callout ${kind.toLowerCase()}"><strong>${kind}</strong>`)
    .replace(/<\/(Note|Tip|Info|Warning)>/g, "</aside>")
    .replace(/<Steps>/g, '<div class="steps">')
    .replace(/<\/Steps>/g, "</div>")
    .replace(/<Step\s+title="([^"]+)"[^>]*>/g, '<section class="step"><h3>$1</h3>')
    .replace(/<\/Step>/g, "</section>")
    .replace(/<ParamField\s+([^>]*)\/>/g, (_, attributes) => {
      const name = attributes.match(/name="([^"]+)"/)?.[1] ?? "Parameter";
      const type = attributes.match(/type="([^"]+)"/)?.[1];
      return `<div class="parameter"><code>${name}</code>${type ? ` <span>${type}</span>` : ""}</div>`;
    });
}

// Sidebar labels come from each page's frontmatter title ("MCP gateway &
// human-in-the-loop"), not its file name ("Mcp Hitl"): link text is what
// search engines read to understand the target page.
const titles = new Map();

function navLabel(page) {
  if (page === "introduction") return "Introduction";
  return titles.get(page) ?? titleFromPage(page);
}

function sidebar(activePage) {
  return config.navigation.tabs.map((tab) => `
    <section class="nav-tab"><p>${escapeHtml(tab.tab)}</p>
      ${tab.groups.map((group) => `<div class="nav-group"><h2>${escapeHtml(group.group)}</h2>${(group.pages ?? []).map((page) => `<a class="${page === activePage ? "active" : ""}" href="${pageUrl(page)}">${escapeHtml(navLabel(page))}</a>`).join("")}</div>`).join("")}
    </section>`).join("");
}

function headTags({ page, title, description, noindex = false }) {
  const url = page ? `${SITE}${pageUrl(page)}` : null;
  const fullTitle = page === "introduction" ? "IdentArk documentation" : `${title} | IdentArk Docs`;
  const jsonLd = url
    ? {
        "@context": "https://schema.org",
        "@type": page === "introduction" ? "WebSite" : "TechArticle",
        ...(page === "introduction" ? { name: "IdentArk documentation" } : { headline: title }),
        description,
        url,
        inLanguage: "en",
        ...(page !== "introduction" && gitDate(`${page}.mdx`) ? { dateModified: gitDate(`${page}.mdx`) } : {}),
        image: OG_IMAGE,
        publisher: {
          "@type": "Organization",
          "@id": `${MAIN_SITE}/#organization`,
          name: "IdentArk",
          url: `${MAIN_SITE}/`,
          logo: { "@type": "ImageObject", url: `${MAIN_SITE}/apple-touch-icon.png` },
        },
        about: { "@type": "SoftwareApplication", "@id": `${MAIN_SITE}/#software`, name: "IdentArk" },
      }
    : null;
  return [
    `<title>${escapeHtml(fullTitle)}</title>`,
    `<meta name="description" content="${escapeHtml(description)}">`,
    `<meta name="robots" content="${noindex ? "noindex" : "index, follow, max-image-preview:large"}">`,
    url && `<link rel="canonical" href="${url}">`,
    url && titles.has(page) && `<link rel="alternate" type="text/markdown" href="${SITE}/${page}.md">`,
    `<meta property="og:site_name" content="IdentArk Docs">`,
    `<meta property="og:type" content="${page === "introduction" ? "website" : "article"}">`,
    `<meta property="og:title" content="${escapeHtml(fullTitle)}">`,
    `<meta property="og:description" content="${escapeHtml(description)}">`,
    url && `<meta property="og:url" content="${url}">`,
    `<meta property="og:image" content="${OG_IMAGE}">`,
    `<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">`,
    `<meta name="twitter:card" content="summary_large_image">`,
    `<meta name="twitter:site" content="@identArk">`,
    `<meta name="twitter:title" content="${escapeHtml(fullTitle)}">`,
    `<meta name="twitter:description" content="${escapeHtml(description)}">`,
    `<meta name="twitter:image" content="${OG_IMAGE}">`,
    jsonLd && `<script type="application/ld+json">${JSON.stringify(jsonLd).replace(/</g, "\\u003c")}</script>`,
  ]
    .filter(Boolean)
    .join("\n");
}

function layout({ page, title, description, content, noindex = false }) {
  const navbar = (config.navbar.links ?? []).map((link) => `<a href="${link.href}">${escapeHtml(link.label)}</a>`).join("");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
${headTags({ page: noindex ? null : page, title, description, noindex })}
<link rel="icon" href="/favicon.svg"><style>
:root{--ink:#102a43;--muted:#58708a;--line:#dbe5ed;--brand:#0b8a7e;--wash:#f6fbfa}*{box-sizing:border-box}body{margin:0;color:var(--ink);font:16px/1.65 Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}a{color:#067b71;text-decoration:none}a:hover{text-decoration:underline}.top{height:64px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 32px;position:sticky;top:0;background:#fff;z-index:2}.top b{font-size:20px}.top nav{display:flex;gap:20px;font-size:14px}.shell{display:grid;grid-template-columns:272px minmax(0,760px);max-width:1180px;margin:auto}.sidebar{border-right:1px solid var(--line);min-height:calc(100vh - 64px);padding:26px 22px}.nav-tab>p{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:700;margin:18px 0 8px}.nav-group{margin:0 0 20px}.nav-group h2{font-size:13px;color:var(--muted);margin:0 0 5px}.nav-group a{display:block;color:var(--ink);padding:4px 9px;border-radius:6px;font-size:14px}.nav-group a.active{background:#e7f6f3;color:#056d64;font-weight:700}.content{padding:52px 56px 80px;min-width:0}.content h1{font-size:42px;line-height:1.12;letter-spacing:-.03em;margin:0 0 16px}.content h2{font-size:26px;line-height:1.25;margin:46px 0 14px}.content h3{font-size:18px;margin:20px 0 8px}.content pre{background:#0d1b2a;color:#e8f2f5;padding:18px;border-radius:10px;overflow:auto}.content code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}.content :not(pre)>code{background:#eef4f7;padding:2px 5px;border-radius:4px}.callout{border-left:4px solid var(--brand);background:var(--wash);padding:14px 17px;margin:22px 0;border-radius:0 8px 8px 0}.callout.warning{border-color:#ca8a04;background:#fffbeb}.steps{border-left:2px solid #b6ddd8;margin:22px 0;padding-left:24px}.step{margin:0 0 28px}.card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:22px 0}.card{display:block;border:1px solid var(--line);border-radius:10px;padding:16px;color:var(--ink)}.card:hover{text-decoration:none;border-color:var(--brand)}.card h3{margin-top:0}.parameter{border:1px solid var(--line);padding:10px;border-radius:6px}.parameter span{color:var(--muted)}@media(max-width:780px){.shell{display:block}.sidebar{display:none}.content{padding:32px 22px}.top{padding:0 18px}.top nav{gap:10px}.top nav a:not(:last-child){display:none}.content h1{font-size:34px}}</style></head>
<body><header class="top"><a href="/"><b>IdentArk</b> <span style="color:var(--muted);font-weight:500">Docs</span></a><nav>${navbar}<a href="${config.navbar.primary.href}">${escapeHtml(config.navbar.primary.label)}</a></nav></header>
<div class="shell"><aside class="sidebar">${sidebar(page)}</aside><main class="content">${content}</main></div>
<footer style="border-top:1px solid var(--line);padding:22px 32px;font-size:14px;color:var(--muted);display:flex;gap:18px;flex-wrap:wrap;justify-content:center"><a href="${MAIN_SITE}">identark.io</a><a href="https://github.com/identArk">GitHub</a><a href="${MAIN_SITE}/trust-proof">Trust proof</a><a href="${MAIN_SITE}/security">Security</a><a href="/llms.txt">llms.txt</a><a href="mailto:hello@identark.io">hello@identark.io</a></footer></body></html>`;
}

await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(join(root, "images"), join(output, "images"), { recursive: true });
await cp(join(root, "favicon.svg"), join(output, "favicon.svg"));

const pages = [];
for (const { page, group } of pagesFromNavigation()) {
  const document = parseDocument(await readFile(join(root, `${page}.mdx`), "utf8"));
  titles.set(page, document.title);
  pages.push({ page, group, ...document });
}

for (const { page, title, description, body } of pages) {
  if (!description || description.length < 50) throw new Error(`${page}.mdx: description must be a real sentence (it is the search snippet)`);
  const html = marked.parse(transformMintlifyMdx(body));
  const destination = page === "introduction" ? join(output, "index.html") : join(output, page, "index.html");
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(destination, layout({ page, title, description, content: html }));
  await mkdir(dirname(join(output, `${page}.md`)), { recursive: true });
  await writeFile(join(output, `${page}.md`), `# ${title}\n\n> ${description}\n\n${mdxToMarkdown(body)}\n`);
}

const spec = JSON.parse(await readFile(join(root, "api-reference", "openapi.json"), "utf8"));
const endpoints = Object.entries(spec.paths ?? {}).flatMap(([path, methods]) => Object.keys(methods).map((method) => `<li><code>${method.toUpperCase()}</code> ${escapeHtml(path)}</li>`)).join("");
const apiDestination = join(output, "api-reference", "endpoints", "index.html");
await mkdir(dirname(apiDestination), { recursive: true });
await writeFile(apiDestination, layout({ page: "api-reference/endpoints", title: "API endpoints", description: "Every endpoint of the IdentArk control plane API (/v1), generated from the public OpenAPI specification.", content: `<h1>API endpoints</h1><p>Generated from the public IdentArk OpenAPI contract. Download the spec: <a href="/api-reference/openapi.json">openapi.json</a>.</p><ul>${endpoints}</ul>` }));
await cp(join(root, "api-reference", "openapi.json"), join(output, "api-reference", "openapi.json"));
await cp(join(root, "images", "og.png"), join(output, "images", "og.png")).catch(() => {});

// 404: Cloudflare Pages serves a top-level 404.html with a real 404 status.
// Without it, Pages falls back to SPA mode and answers every unknown URL with
// the homepage and a 200.
await writeFile(join(output, "404.html"), layout({
  page: null,
  noindex: true,
  title: "Page not found",
  description: "This IdentArk documentation page does not exist.",
  content: `<h1>Page not found</h1><p>This page doesn't exist or has moved. Start from the <a href="/">documentation home</a>, the <a href="/quickstart/">quickstart</a> or the <a href="/api-reference/introduction/">API reference</a>.</p>`,
}));

const sitemapUrls = [
  ...pages.map(({ page }) => ({ loc: `${SITE}${pageUrl(page)}`, lastmod: gitDate(`${page}.mdx`) })),
  { loc: `${SITE}/api-reference/endpoints/`, lastmod: gitDate("api-reference/openapi.json") },
];
await writeFile(join(output, "sitemap.xml"), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${sitemapUrls.map(({ loc, lastmod }) => `  <url><loc>${loc}</loc>${lastmod ? `<lastmod>${lastmod}</lastmod>` : ""}</url>`).join("\n")}
</urlset>
`);

await writeFile(join(output, "robots.txt"), `# docs.identark.io
# Cloudflare may prepend its managed AI-crawler block above these lines.
User-agent: *
Allow: /

Sitemap: ${SITE}/sitemap.xml
`);

const llmsIndex = `# IdentArk documentation

> IdentArk is a control plane for AI agents: agents get a scoped session instead of your API keys, risky actions wait for human approval, and every decision leaves an audit trail.

These are the developer docs for the IdentArk control plane, the Python and TypeScript SDKs (\`pip install identark\`, \`npm install identark\`) and the IdentArk CLI (\`pip install identark-cli\`). Every page below is also available as Markdown by adding \`.md\` to its path, and [llms-full.txt](${SITE}/llms-full.txt) contains all of them in one file. Product overview: ${MAIN_SITE}/llms.txt

${config.navigation.tabs.flatMap((tab) => tab.groups).map((group) => `## ${group.group}

${(group.pages ?? []).map((page) => {
  const p = pages.find((x) => x.page === page);
  const href = page === "introduction" ? `${SITE}/` : `${SITE}/${page}.md`;
  return `- [${navLabel(page)}](${href}): ${p.description}`;
}).join("\n")}`).join("\n\n")}

## Optional

- [OpenAPI specification](${SITE}/api-reference/openapi.json): machine-readable contract for every /v1 endpoint
- [Python SDK source](https://github.com/identArk/identark)
- [TypeScript SDK source](https://github.com/identArk/identark-js)
- [CLI source](https://github.com/identArk/identark-cli)
`;
await writeFile(join(output, "llms.txt"), llmsIndex);
await writeFile(join(output, "llms-full.txt"), `${llmsIndex}\n---\n\n${pages.map(({ page, title, description, body }) => `# ${title}\n\nURL: ${SITE}${pageUrl(page)}\n\n> ${description}\n\n${mdxToMarkdown(body)}`).join("\n\n---\n\n")}\n`);

// Google discovered these former navigation URLs before the static-site
// migration. Preserve their destinations without reviving the old SPA fallback
// that returned the home page for arbitrary URLs.
const legacyRedirects = [
  ["/cli", "/guides/cli/"],
  ["/cli/", "/guides/cli/"],
  ["/introduction", "/"],
  ["/introduction/", "/"],
];
for (const [, destination] of legacyRedirects) {
  await readFile(join(output, destination, "index.html"), "utf8");
}
await writeFile(join(output, "_redirects"), legacyRedirects.map(([source, destination]) => `${source} ${destination} 301`).join("\n") + "\n");

await writeFile(join(output, "_headers"), `# Keep the pages.dev mirror out of search results; the canonical host is ${SITE}.
https://:project.pages.dev/*
  X-Robots-Tag: noindex

# Markdown is an alternate representation of each HTML page, not a separate
# search result. HTTP Link works for non-HTML resources without hiding the
# Markdown from coding assistants or crawlers.
${pages.map(({ page }) => `/${page}.md\n  Link: <${SITE}${pageUrl(page)}>; rel="canonical"`).join("\n\n")}
`);

console.log(`Built ${pages.length} documentation pages + sitemap, robots, llms.txt, llms-full.txt, 404 in ${output}`);
