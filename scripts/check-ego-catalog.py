"""Check the generated catalogue itself, excluding the global navigation."""
from html.parser import HTMLParser
from pathlib import Path


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'li' and 'data-id' in dict(attrs):
            self.active = True
        if self.active and tag == 'a':
            self.links.append(dict(attrs)['href'])

    def handle_endtag(self, tag):
        if tag == 'li':
            self.active = False


dist = Path('dist')
catalogue = Index()
catalogue.feed((dist / 'catalog/index.html').read_text())
urls = {'/Embodied-AI-Roadmap/' + path.relative_to(dist).as_posix()[:-10]
        for path in dist.rglob('index.html')}
links = set(catalogue.links)
assert urls == links, (sorted(urls - links), sorted(links - urls))
assert len(links) == len(catalogue.links)
assert '手腕同步误差计算器' in (dist / '03-perception/ego-wrist-lab/index.html').read_text()
assert '双手' in (dist / 'ego/index.html').read_text()
print('PASS handbook catalogue', len(links), 'unique pages')
