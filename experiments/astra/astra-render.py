"""Build the self-contained article with Python 3 and Pandoc 3. Run from any directory."""
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
def read(name):
    return (root / name).read_text()

doc = subprocess.check_output(["pandoc", "-f", "gfm", "--wrap=none", "--no-highlight",
                               "-t", "html5", str(root / "astra-writeup.md")], text=True)
intro, body = doc.split("<!-- examples -->")
intro = intro.split("</h1>")[1].strip()
headline, intro = intro.split("</h2>")
headline = re.sub(r"<h2.*?>", "", headline).replace("−334 days.", "<em>−334 days.</em>")
paragraphs = re.findall('<p>(.*?)</p>', intro, re.S)
# Use plain links and static text, including when JS is unavailable.
sections = re.split("(?=<h2 )", body.strip())
assert len(sections) == 8
main = ""
for i, text in enumerate(sections[1:], 1):
    text = text.replace('<table>', '<div tabindex="0" role="region" aria-label="Data table" class="table"><table>').replace('</table>', '</table></div>')
    if i == 1:
        text = text.replace('<div tabindex', read('astra-chart.html') + '<div tabindex', 1)
    if i == 3:
        text = text.replace('<h3 id="why-half-strength', '</section><section class="part training"><h3 id="why-half-strength')
    main += f'<section class="part part{i}"><div class="index">0{i} / 07</div>{text}</section>'
fields = {'headline': headline,'byline':paragraphs[0], 'links':paragraphs[1],
          'intro': ''.join(f'<p>{p}</p>' for p in paragraphs[2:]),
          'examples': read('astra-examples.html'), 'article':main}
page = read('astra-layout.html')
for k, v in fields.items():
    page = page.replace('@@'+k+'@@', v)
assert '@@' not in page
page = "\n".join(line.rstrip() for line in page.splitlines()).strip() + "\n"
(root / 'astra-space/index.html').write_text(page)
