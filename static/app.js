const $ = id => document.getElementById(id);
const input = $('question');
let chapter = null;
let busy = false;

function element(tag, className, text) {
  const item = document.createElement(tag);
  item.className = className;
  if (text !== undefined) item.textContent = text;
  return item;
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Check your input and try again.');
  }
  return response;
}

function refresh() {
  $('send').disabled = busy || !chapter || input.value.trim().length < 2;
  input.disabled = busy || !chapter;
  $('change').disabled = busy;
  $('sample').disabled = busy;
  $('choose').disabled = busy;
}

function showChapter(info) {
  chapter = info;
  $('landing').hidden = !!chapter;
  $('study').hidden = !chapter;
  $('start').hidden = false;
  $('log').replaceChildren();
  input.value = '';
  input.style.height = '';
  if (chapter) {
    $('docName').textContent = chapter.name;
    $('docStats').textContent = chapter.pages + ' pages · ' + chapter.chunks + ' passages';
    $('suggestions').hidden = !chapter.hasDiagrams;
    $('hint').textContent = chapter.hasDiagrams
      ? 'Try a question below or write your own.' : 'Ask a question about the text in your PDF.';
    sessionStorage.setItem('chapter', JSON.stringify(chapter));
  } else {
    sessionStorage.removeItem('chapter');
  }
  refresh();
}

async function upload(file, sample = false) {
  if (busy || (!file && !sample)) return;
  busy = true;
  refresh();
  $('error').hidden = true;
  $('dropTitle').textContent = 'Reading your chapter…';
  $('limits').textContent = 'Indexing passages on this device';
  $('choose').textContent = 'Processing…';
  try {
    if (sample) {
      const pdf = await request('/sample.pdf');
      file = new File([await pdf.blob()], 'Sound.pdf', {type: 'application/pdf'});
    }
    const form = new FormData();
    form.append('file', file);
    const response = await request('/upload', {method: 'POST', body: form});
    showChapter({...await response.json(), name: file.name});
  } catch (err) {
    $('error').textContent = err.message;
    $('error').hidden = false;
  } finally {
    busy = false;
    $('dropTitle').textContent = 'Drop your PDF here';
    $('limits').textContent = 'One chapter · Up to 20 MB';
    $('choose').textContent = 'Choose PDF';
    $('file').value = '';
    refresh();
  }
}

function sources(passages, caption) {
  const box = element('details', 'sources');
  const pages = [...new Set(passages.flatMap(s => s.pages))].sort((a, b) => a - b);
  box.append(element('summary', '', 'Sources · ' + (pages.length === 1 ? 'Page ' : 'Pages ') + pages.join(', ')));
  if (caption) {
    const entry = element('div', 'source');
    entry.append(element('strong', '', 'Diagram notes'), element('p', '', caption));
    box.append(entry);
  }
  for (const passage of passages) {
    const entry = element('div', 'source');
    const title = 'p. ' + passage.pages.join(', ') + ' · ' + passage.section + ' · Similarity ' + passage.score.toFixed(3);
    entry.append(element('strong', '', title), element('p', '', passage.text));
    box.append(entry);
  }
  box.addEventListener('toggle', () => {
    if (box.open) box.closest('.reply').scrollIntoView({block: 'start'});
  });
  return box;
}

function diagram(data) {
  const button = element('button', 'figure');
  const img = element('img', '');
  img.src = data.url;
  img.alt = data.description;
  button.title = 'Enlarge diagram';
  button.append(img, element('span', '', data.title));
  button.onclick = () => {
    $('fullImage').src = data.url;
    $('fullImage').alt = data.description;
    $('lightbox').showModal();
  };
  return button;
}

async function ask(question) {
  if (!chapter || busy || question.length < 2) return;
  busy = true;
  input.value = '';
  input.style.height = '';
  refresh();
  $('start').hidden = true;
  const bubble = element('div', 'ask', question);
  const reply = element('article', 'reply');
  const mark = element('img', '');
  mark.src = '/static/mark.svg';
  mark.alt = '';
  const content = element('div', 'explanation');
  const answer = element('p', 'waiting', 'Reading the chapter…');
  content.append(element('b', '', 'Folio'), answer);
  reply.append(mark, content);
  $('log').append(bubble, reply);
  bubble.scrollIntoView({block: 'start'});
  try {
    const response = await request('/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({topicId: chapter.topicId, question})
    });
    const data = await response.json();
    answer.className = 'answer';
    answer.textContent = data.answer;
    if (data.sources.length) content.append(sources(data.sources, data.diagramSource));
    if (data.image) {
      const figure = diagram(data.image);
      reply.append(figure);
      await figure.querySelector('img').decode().catch(() => {});
    }
  } catch (err) {
    answer.className = 'error';
    answer.textContent = err.message;
    input.value = question;
  } finally {
    busy = false;
    refresh();
    bubble.scrollIntoView({block: 'start'});
    if (window.matchMedia('(pointer:fine)').matches) input.focus({preventScroll: true});
  }
}

$('choose').onclick = () => $('file').click();
$('file').onchange = e => upload(e.target.files[0]);
$('sample').onclick = () => upload(null, true);
$('change').onclick = () => showChapter(null);
$('helpBtn').onclick = () => $('info').showModal();
for (const modal of document.querySelectorAll('dialog')) {
  modal.querySelector('.close').onclick = () => modal.close();
  modal.onclick = e => { if (e.target === modal) modal.close(); };
}
for (const name of ['dragover', 'dragleave', 'drop']) {
  $('drop').addEventListener(name, event => {
    event.preventDefault();
    $('drop').classList.toggle('over', name === 'dragover');
    if (name === 'drop') upload(event.dataTransfer.files[0]);
  });
}
for (const button of $('suggestions').children) {
  button.onclick = () => ask(button.textContent.trim());
}
$('composer').onsubmit = event => {
  event.preventDefault();
  ask(input.value.trim());
};
input.oninput = () => {
  input.style.height = 'auto';
  input.style.height = input.scrollHeight + 'px';
  refresh();
};
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask(input.value.trim());
  }
};
showChapter(JSON.parse(sessionStorage.getItem('chapter') || 'null'));
