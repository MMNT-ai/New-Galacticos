"use client";

import React from "react";

/**
 * Clean, zero-dependency, XSS-safe ChatGPT-style Markdown renderer.
 * Supports headings, bold, italic, inline code pills, ordered/unordered lists,
 * blockquotes, markdown tables, fenced code blocks, and horizontal rules.
 */

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Matches: **bold**, `code`, *italic*, or [label](url)
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*|\[[^\]]+\]\(https?:\/\/[^)]+\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(<React.Fragment key={key++}>{text.slice(lastIndex, match.index)}</React.Fragment>);
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(
        <strong key={key++} className="font-semibold text-[var(--ink)]">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code
          key={key++}
          className="mx-0.5 inline-block rounded-md border border-[var(--line)] bg-[var(--panel-2)] px-1.5 py-0.5 font-mono text-[0.84em] font-semibold text-[var(--ink)] tabular-nums"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(
        <em key={key++} className="italic text-[var(--muted)]">
          {token.slice(1, -1)}
        </em>
      );
    } else if (token.startsWith("[")) {
      const mLink = token.match(/^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/);
      if (mLink) {
        nodes.push(
          <a
            key={key++}
            href={mLink[2]}
            target="_blank"
            rel="noopener noreferrer"
            className="font-medium text-[var(--cyan)] underline decoration-dotted underline-offset-4 hover:opacity-80"
          >
            {mLink[1]}
          </a>
        );
      } else {
        nodes.push(<React.Fragment key={key++}>{token}</React.Fragment>);
      }
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(<React.Fragment key={key++}>{text.slice(lastIndex)}</React.Fragment>);
  }
  return nodes;
}

function isTableSeparator(line: string): boolean {
  return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
}

function parseTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

export function AgentMarkdown({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let bKey = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      i++; // skip closing ```
      blocks.push(
        <div key={bKey++} className="my-3 overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--panel)]">
          {lang && (
            <div className="border-b border-[var(--line)] bg-[var(--panel-2)] px-3.5 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--faint)]">
              {lang}
            </div>
          )}
          <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-relaxed text-[var(--ink)]">
            <code>{codeLines.join("\n")}</code>
          </pre>
        </div>
      );
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      blocks.push(<hr key={bKey++} className="my-4 border-[var(--line)]" />);
      i++;
      continue;
    }

    // Headings
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (hMatch) {
      const level = hMatch[1].length;
      const text = hMatch[2];
      if (level === 1) {
        blocks.push(
          <h2 key={bKey++} className="font-display mb-2 mt-4 text-lg font-bold tracking-tight text-[var(--ink)] first:mt-0">
            {renderInline(text)}
          </h2>
        );
      } else if (level === 2) {
        blocks.push(
          <h3 key={bKey++} className="font-display mb-2 mt-4 text-[15.5px] font-bold text-[var(--ink)] first:mt-0">
            {renderInline(text)}
          </h3>
        );
      } else {
        blocks.push(
          <h4 key={bKey++} className="font-display mb-1.5 mt-3 text-sm font-bold text-[var(--ink)] first:mt-0">
            {renderInline(text)}
          </h4>
        );
      }
      i++;
      continue;
    }

    // Markdown Table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = parseTableRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|") && !lines[i].trim().startsWith("#")) {
        rows.push(parseTableRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={bKey++} className="my-3.5 overflow-x-auto rounded-xl border border-[var(--line)] bg-[var(--panel)]">
          <table className="w-full border-collapse text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[var(--line)] bg-[var(--panel-2)] text-[11px] font-semibold text-[var(--muted)]">
                {headers.map((h, hi) => (
                  <th key={hi} className="px-3.5 py-2.5 text-start font-semibold">
                    {renderInline(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--line)]">
              {rows.map((r, ri) => (
                <tr key={ri} className="transition hover:bg-[var(--panel-2)]/50">
                  {headers.map((_, ci) => (
                    <td key={ci} className="px-3.5 py-2 text-[var(--ink)]">
                      {renderInline(r[ci] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const qLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        qLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      blocks.push(
        <blockquote
          key={bKey++}
          className="my-3 border-s-2 border-[var(--cyan)] bg-[var(--panel-2)]/60 py-2 pe-3 ps-3.5 text-[13.5px] leading-relaxed text-[var(--muted)]"
        >
          {renderInline(qLines.join(" "))}
        </blockquote>
      );
      continue;
    }

    // Ordered list
    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ""));
        i++;
      }
      blocks.push(
        <ol key={bKey++} className="my-2.5 list-decimal space-y-2 ps-5 text-[14.5px] leading-[1.7] text-[var(--ink)] marker:font-semibold marker:text-[var(--faint)]">
          {items.map((it, ii) => (
            <li key={ii} className="ps-1">
              {renderInline(it)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Unordered list (- , * , • )
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i++;
      }
      blocks.push(
        <ul key={bKey++} className="my-2.5 list-disc space-y-1.5 ps-5 text-[14.5px] leading-[1.7] text-[var(--ink)] marker:text-[var(--faint)]">
          {items.map((it, ii) => (
            <li key={ii} className="ps-1">
              {renderInline(it)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Paragraph (coalesce contiguous plain lines)
    const pLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^(#{1,3}\s|```|[-*•]\s|\d+[.)]\s|>|-{3,}|\*{3,})/.test(lines[i].trim())
    ) {
      if (lines[i].includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) break;
      pLines.push(lines[i].trim());
      i++;
    }
    blocks.push(
      <p key={bKey++} className="my-2 text-[14.5px] leading-[1.75] text-[var(--ink)] first:mt-0">
        {renderInline(pLines.join(" "))}
      </p>
    );
  }

  return <div className="space-y-1 break-words">{blocks}</div>;
}
