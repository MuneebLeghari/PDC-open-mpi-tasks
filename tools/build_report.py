"""
Build the PDF submission report: Report_23F-0663.pdf

    python tools/build_report.py

Steps: collect source code, outputs and screenshots for Q1-Q3, write
Report_23F-0663.html, then print it to PDF with headless Microsoft Edge
(or Chrome). >>> Set GITHUB_URL below to your real repository link first. <<<
"""
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

GITHUB_URL = "https://github.com/MuneebLeghari/PDC-open-mpi-tasks"

NAME, ROLL = "Muhammad Muneeb Ahmad", "23F-0663"
BASE = Path(__file__).resolve().parent.parent
REPO = BASE / "PDC-A4-23F-0663"
OUT_HTML = BASE / "Report_23F-0663.html"
OUT_PDF = BASE / "Report_23F-0663.pdf"


def esc(s): return html.escape(s)
def code(path): return f'<pre class="code">{esc(path.read_text())}</pre>'
def out(path): return f'<pre class="term">{esc(path.read_text())}</pre>'
def img(rel, w="100%"): return f'<img src="{rel}" style="width:{w}">'


def _inline(t: str) -> str:
    t = esc(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def md_to_html(md: str) -> str:
    """Small Markdown subset: headings, paragraphs, bullets (with wrapped lines),
    bold/italic/code, code fences, tables and images."""
    out, para, table, items = [], [], [], []
    in_code = False

    def flush():
        nonlocal para, table, items
        if para:
            out.append(f"<p>{_inline(' '.join(para))}</p>"); para = []
        if items:
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>"); items = []
        if table:
            rows = [r for r in table if not re.match(r"^\|[\s|:-]+\|$", r)]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            h = "".join(f"<th>{_inline(c)}</th>" for c in cells[0])
            b = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f'<table class="md"><tr>{h}</tr>{b}</table>'); table = []

    for line in md.splitlines():
        if line.startswith("```"):
            flush()
            out.append("</pre>" if in_code else '<pre class="term">')
            in_code = not in_code
            continue
        if in_code:
            out.append(esc(line)); continue
        st = line.strip()
        m = re.match(r"(#{1,4}) (.*)", line)
        if m:
            flush(); lvl = min(len(m.group(1)) + 2, 5)
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>"); continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", st)
        if m:
            flush(); out.append(img("PDC-A4-23F-0663/" + m.group(2), "88%")); continue
        if st.startswith("|"):
            if para or items: flush()
            table.append(st); continue
        if st.startswith(("- ", "* ")):
            if para or table: flush()
            items.append(st[2:]); continue
        if not st:
            flush(); continue
        if items and line.startswith(" "):      # wrapped continuation of a bullet
            items[-1] += " " + st; continue
        if items or table: flush()
        para.append(st)
    flush()
    return "\n".join(out)


def section_program(title, src, shots, notes):
    parts = [f"<h3>{title}</h3>", f"<p>{notes}</p>", "<h4>Source code</h4>", code(src),
             "<h4>Output screenshots</h4>"]
    for s in shots:
        parts.append(f'<p class="cap">{esc(s.stem)}</p>' + img(s.relative_to(BASE).as_posix(), "85%"))
    return "\n".join(parts)


def main():
    q1, q2 = BASE / "Q1", BASE / "Q2"
    sh = lambda q, pat: sorted((q / "screenshots").glob(pat))
    body = []
    body.append(f"""
<div class="cover">
  <h1>PDC Assignment 4 &mdash; Programming Using the Message-Passing Paradigm</h1>
  <p class="who"><b>{NAME}</b> &nbsp;|&nbsp; Roll No: <b>{ROLL}</b></p>
  <p class="gh">GitHub repository: <a href="{GITHUB_URL}">{GITHUB_URL}</a></p>
  <p>Environment: Intel Core i5-7300U (2 cores / 4 threads), 7.9 GB RAM, Windows 10 Pro 22H2.
     MPI programs (Q1, Q2) were compiled with <code>mpicc</code> (OpenMPI, gcc) and run with
     <code>mpirun</code> on Ubuntu (WSL2) on this machine. Q3 uses Python 3.13 multiprocessing.
     Build/run scripts: <code>Q1/run_q1.sh</code>, <code>Q2/run_q2.sh</code>, <code>python src/main.py</code>.</p>
</div>""")

    body.append("<h2>Question 1 &mdash; Ring Communication &amp; Deadlock-Safe MPI</h2>")
    body.append(section_program("Program 1A: Point-to-Point Message Chain", q1 / "program1A_chain.c",
        sh(q1, "1A*.png"),
        "Chain 42 &rarr; 84 &rarr; 94 using MPI_Send/MPI_Recv with a distinct tag per hop (101, 102, 103). "
        "The communication graph is acyclic and each send has exactly one matching receive, so it cannot deadlock."))
    body.append(section_program("Program 1B (Version 1): Ring with blocking sends, odd/even ordering",
        q1 / "program1B_v1_blocking.c", sh(q1, "1B_v1*.png"),
        "If every rank called MPI_Send first, all of them could block waiting for a receive, which is a circular wait. "
        "Even ranks send then receive and odd ranks receive then send, which breaks the cycle."))
    body.append(section_program("Program 1B (Version 2): Ring with MPI_Isend / MPI_Irecv / MPI_Waitall",
        q1 / "program1B_v2_nonblocking.c", sh(q1, "1B_v2*.png") + sh(q1, "1B_compare.png"),
        "Non-blocking calls return at once, so every rank posts its receive and send before blocking in MPI_Waitall. "
        "The output lines are identical to Version 1; only the print order differs, because MPI ranks print concurrently."))
    body.append(section_program("Program 1C: All-to-All Exchange using only MPI_Send / MPI_Recv",
        q1 / "program1C_alltoall.c", sh(q1, "1C*.png"),
        "Strategy: partners are visited in increasing rank order, and in each pair the lower rank sends first. "
        "The proof in the header comment shows that a cycle of waits would need rank a &lt; a, so the exchange is deadlock-free. "
        "Verified for p = 3: process j holds recv_buf[i] = i*10 + j."))

    body.append("<h2>Question 2 &mdash; MPI Collective Operations</h2>")
    body.append(section_program("Program 2A: Parallel Array Sum with MPI_Scatter &amp; MPI_Reduce",
        q2 / "program2A_scatter_reduce.c", sh(q2, "2A*.png"),
        "N = 1,000,000; the global sum 500000500000 = N(N+1)/2 gives PASS for p = 1, 2 and 4. The timed region "
        "(MPI_Wtime) covers Scatter + local sum + Reduce. For an array this small the time is dominated by "
        "communication (Scatter moves 4 MB), so adding processes barely changes it. That is expected: one addition "
        "per element is far cheaper than moving the element."))
    body.append(section_program("Program 2B: Distributed Prime Counter with MPI_Bcast &amp; MPI_Gather",
        q2 / "program2B_prime_counter.c", sh(q2, "2B*.png"),
        "a and b are packed into one long[2] array and sent with a single MPI_Bcast. chunk = ceil((b-a+1)/p). "
        "The local counts are collected with MPI_Gather into counts[p]. Total = 9592, which matches the known "
        "value &pi;(100000) = 9592."))
    body.append(section_program("Program 2C: Matrix-Vector Multiplication with Bcast, Scatter &amp; Gather",
        q2 / "program2C_matvec.c", sh(q2, "2C*.png"),
        "x is broadcast, the rows of A (M = 8) are scattered M/p per process, and the partial results are gathered "
        "into y. For both p = 2 and p = 4 the result is y = [168, 204, 240, 276, 312, 348, 384, 420], equal to the serial result."))

    body.append("<h2>Question 3 &mdash; Parallel Performance Analyzer</h2>")
    body.append(f'<p>The full project, with commit history, is in the folder <code>PDC-A4-23F-0663/</code> and on GitHub: '
                f'<a href="{GITHUB_URL}">{GITHUB_URL}</a>. Its README is reproduced below.</p>')
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    body.append(md_to_html(readme))
    body.append("<h3>Source: src/main.py</h3>" + code(REPO / "src" / "main.py"))
    body.append("<h3>Source: src/workload.py</h3>" + code(REPO / "src" / "workload.py"))
    body.append("<h3>Source: src/metrics.py</h3>" + code(REPO / "src" / "metrics.py"))
    body.append("<h3>Source: src/plot.py</h3>" + code(REPO / "src" / "plot.py"))

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>PDC Assignment 4 - {ROLL}</title>
<style>
 @page {{ size: A4; margin: 16mm 14mm; }}
 body {{ font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 11pt; color:#222; line-height:1.4; }}
 h1 {{ font-size: 20pt; margin: 0 0 8px; }} h2 {{ font-size: 16pt; border-bottom: 2px solid #257de0; padding-bottom:3px; margin-top: 26px; page-break-before: always; }}
 h3 {{ font-size: 13pt; margin-top: 20px; color:#1757ac; }} h4 {{ font-size: 11pt; margin: 12px 0 4px; }}
 h5 {{ font-size: 11pt; }}
 .cover {{ border: 1px solid #ccc; padding: 14px 18px; border-radius: 6px; }}
 .gh {{ font-size: 12pt; background:#eef5fd; padding:6px 10px; border-radius:4px; }}
 pre {{ white-space: pre-wrap; word-break: break-word; }}
 pre.code {{ font-family: Consolas, monospace; font-size: 8pt; background:#f6f8fa; border:1px solid #e1e4e8; padding:8px; border-radius:4px; }}
 pre.term {{ font-family: Consolas, monospace; font-size: 8pt; background:#1e1e1e; color:#ddd; padding:8px; border-radius:4px; }}
 pre.tbl {{ font-family: Consolas, monospace; font-size: 8pt; margin:0; }}
 code {{ font-family: Consolas, monospace; font-size: 9.5pt; background:#f2f2f2; padding:0 3px; }}
 img {{ display:block; margin: 6px auto 12px; page-break-inside: avoid; }}
 table.md {{ border-collapse: collapse; margin: 6px 0 12px; font-size: 10pt; }}
 table.md th, table.md td {{ border: 1px solid #ccc; padding: 3px 8px; text-align: left; }}
 table.md th {{ background: #eef5fd; }}
 .cap {{ font-size: 9pt; color:#666; margin: 8px 0 0; text-align:center; }}
</style></head><body>
{''.join(body)}
</body></html>"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print("Wrote", OUT_HTML.name)

    browser = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              shutil.which("msedge") or "", shutil.which("google-chrome") or ""]:
        if c and Path(c).exists():
            browser = c; break
    if not browser:
        sys.exit("No Edge/Chrome found: open Report_23F-0663.html and print it to PDF manually.")
    import tempfile
    OUT_PDF.unlink(missing_ok=True)
    # Separate profile (works even if Edge is already open). Print into a temp
    # folder first, because Edge mishandles '#' and similar characters in the output path.
    import time
    tmp = Path(tempfile.mkdtemp())
    tmp_pdf = tmp / "report.pdf"
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={tmp / 'profile'}", f"--print-to-pdf={tmp_pdf}",
                    OUT_HTML.as_uri()], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=180)
    # The launcher can exit before the headless child finishes; wait until the
    # file exists and its size has stopped changing.
    last = -1
    for _ in range(120):
        time.sleep(1)
        size = tmp_pdf.stat().st_size if tmp_pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    if tmp_pdf.exists():
        shutil.move(str(tmp_pdf), OUT_PDF)
    shutil.rmtree(tmp, ignore_errors=True)
    if not OUT_PDF.exists():
        sys.exit("PDF printing failed: open Report_23F-0663.html in a browser and Print -> Save as PDF.")
    print("Wrote", OUT_PDF.name)


if __name__ == "__main__":
    main()
