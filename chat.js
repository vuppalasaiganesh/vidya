'use strict';
const $ = id => document.getElementById(id);
const main = document.querySelector('main');
const form = document.querySelector('form');
const hint = 'Chats are saved in this browser. Open History to resume.';
let historyRows = [], model, active = null;

function message(role, text) {
  $('intro').hidden = true;
  const row = document.createElement('article');
  row.className = role;
  if (role === 'assistant') {
    const name = document.createElement('strong');
    name.textContent = '✳ Vidya';
    row.append(name);
  }
  const content = document.createElement('div');
  content.textContent = text;
  row.append(content);
  if (role === 'assistant') {
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.textContent = 'Copy';
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(content.textContent);
        copy.textContent = 'Copied';
      } catch { copy.textContent = 'Select text to copy'; }
      setTimeout(() => copy.textContent = 'Copy', 1600);
    };
    const speak = document.createElement('button');
    speak.type = 'button';
    speak.className = 'readReply';
    speak.textContent = 'Read aloud';
    speak.onclick = () => playReply(content.textContent, speak);
    const teach = document.createElement('button');
    teach.textContent = 'Correct answer';
    teach.onclick = () => {
      if (!active && !mediaBusy) correctAnswer(row.previousElementSibling.querySelector('div').textContent,content.textContent);
    };
    const draft = document.createElement('button');
    draft.textContent = 'Make document';
    draft.onclick = () => openStudio(content.textContent);
    row.append(copy, speak, teach, draft);
  }
  const remember = document.createElement('button');
  remember.textContent = 'Save note';
  remember.onclick = () => {
    if (active) return;
    $('title').value = '';
    $('note').value = content.textContent.slice(0,500);
    $('library').click();
    if (content.textContent.length > 500) $('notice').textContent = 'First 500 characters copied. Edit before saving.';
  };
  row.append(remember);
  $('thread').append(row);
  main.scrollTop = main.scrollHeight;
  return content;
}

function busy(on) {
  for (const key of ['memory','corrections','documents','tools','library','past','persist','artButton','agent','review']) $(key).disabled = on;
  $('clear').disabled = $('temp').disabled = $('input').disabled = on;
  $('send').textContent = on ? 'Stop' : 'Send ↑';
  $('send').disabled = false;
}
const post = (path, body) => fetch(path, {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
});
async function cancel(job) {
  job.stopped = true;
  $('send').disabled = true;
  $('status').textContent = 'Stopping…';
  if (job.id) {
    try { await post('/cancel', {id: job.id}); }
    catch { job.reader?.cancel(); }
  }
}

async function stream(job, messages, reply) {
  const response = await post('/v1/chat/completions', {
    model: model.id, messages:messages.map(({role,content})=>({role,content})), temperature: Number($('temp').value), stream: true,
    max_tokens: Math.min(512, model.context),
    vidya: {corrections:$('corrections').checked, memory:$('memory').checked, documents:$('documents').checked, tools:$('tools').checked, agent:$('agent').checked, review:$('review').checked}
  });
  if (!response.ok) throw Error((await response.json()).error.message);
  const reader = job.reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const {done,value} = await reader.read();
    if (done) throw Error('The response was interrupted.');
    buffer += decoder.decode(value, {stream:true});
    const events = buffer.split('\n\n');
    buffer = events.pop();
    for (const event of events) {
      const data = event.slice(6);
      if (data === '[DONE]') return;
      const part = JSON.parse(data);
      if (part.error) throw Error(part.error.message);
      if (!job.id) {
        job.id = part.id;
        if (job.stopped) void cancel(job);
      }
      if (part.vidya_sources) { job.sources = part.vidya_sources; showSources(reply, job.sources); }
      const choice = part.choices[0];
      if (choice.finish_reason) job.reason = choice.finish_reason;
      if (choice.delta.content) {
        const follow = main.scrollHeight-main.scrollTop-main.clientHeight < 90;
        reply.append(document.createTextNode(choice.delta.content));
        if (follow) main.scrollTop = main.scrollHeight;
      }
    }
  }
}

form.onsubmit = async event => {
  event.preventDefault();
  if (active) return cancel(active);
  if (mediaBusy) return;
  stopReading();
  const content = $('input').value.trim();
  if (!content || !model) return;
  const job = active = {stopped:false};
  const messages = [...historyRows, {role:'user', content}];
  const question = message('user',content);
  const reply = message('assistant','');
  $('input').value = '';
  $('status').textContent = 'Generating on this computer…';
  busy(true);
  try {
    await stream(job,messages,reply);
    if (!reply.textContent.trim()) throw Error(job.stopped ? 'Stopped.' : 'No text returned. Try another prompt.');
    historyRows = [...messages, {role:'assistant', content:reply.textContent, sources:job.sources}];
    $('status').textContent = job.stopped ? 'Stopped. Partial reply retained.' :
      job.reason === 'length' ? 'Reply reached the token limit.' : historyHint();
    if ($('aloud').checked && !job.stopped) {
      try { playReply(reply.textContent,reply.parentElement.querySelector('.readReply')); }
      catch { $('status').textContent = 'Local speech playback unavailable.'; }
    }
    if ($('persist').checked) {
      try { await saveChat(); }
      catch { $('status').textContent = 'Browser storage unavailable. This exchange was not saved.'; }
    }
  } catch (err) {
    question.parentElement.remove();
    reply.parentElement.remove();
    $('intro').hidden = historyRows.length !== 0;
    $('input').value = content;
    $('status').textContent = err.message;
  } finally {
    active = null;
    busy(false);
    $('input').focus();
  }
};
$('input').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
};
$('temp').oninput = () => $('value').textContent = $('temp').value;
$('clear').onclick = () => {
  stopReading();
  currentChat = null;
  historyRows = [];
  $('thread').replaceChildren();
  $('intro').hidden = false;
  $('input').value = '';
  $('status').textContent = historyHint();
  $('input').focus();
};
for (const button of document.querySelectorAll('#ideas button')) {
  button.onclick = () => {
    $('input').value = button.textContent + ' — ';
    $('input').focus();
  };
}
fetch('/v1/models').then(r => r.json()).then(({data}) => {
  model = data[0];
  $('model').textContent = model.id+' · '+model.precision.toUpperCase()+' · '+(model.device==='mps'?'Metal':model.device.toUpperCase())+(model.semantic?' · Hybrid search':'');
  busy(false);
  $('input').focus();
}).catch(() => $('status').textContent = 'Unable to connect to the local model.');

function showSources(reply, sources) {
  const detail = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'Context supplied · '+sources.length;
  detail.append(summary);
  for (const source of sources) {
    const heading = document.createElement('strong');
    heading.textContent = source.label;
    const excerpt = document.createElement('div');
    excerpt.textContent = source.text;
    detail.append(heading, excerpt);
    if (source.url && source.url.startsWith('https://')) {
      const link = document.createElement('a');
      link.href = source.url;
      link.rel = 'noopener noreferrer';
      link.target = '_blank';
      link.textContent = source.url;
      detail.append(link);
    }
  }
  reply.parentElement.append(detail);
}
async function libraryRequest(path, body) {
  const response = await (body ? post(path, body) : fetch(path));
  const data = await response.json();
  if (!response.ok) throw Error(data.error.message);
  return data;
}
let savedItems = [];
async function refreshLibrary() {
  savedItems = (await libraryRequest('/library')).items;
  $('items').replaceChildren();
  if (!savedItems.length) $('items').textContent = 'No saved items yet.';
  for (const item of savedItems) {
    const row = document.createElement('section');
    const title = document.createElement('strong');
    title.textContent = item.title;
    const description = document.createElement('p');
    description.textContent = item.note ?? ('Document · '+item.size.toLocaleString()+' characters');
    row.append(title, description);
    if (item.kind === 'memory') {
      const edit = document.createElement('button');
      edit.textContent = 'Edit';
      edit.onclick = () => {
        $('title').value = item.title;
        $('note').value = item.note;
        $('note').focus();
      };
      row.append(edit);
    }
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.onclick = async () => {
      if (!confirm('Remove '+item.title+' from your library?')) return;
      try {
        await libraryRequest('/library/delete', {id:item.id});
        await refreshLibrary();
        $('notice').textContent = 'Removed from library. Existing chat replies are unchanged.';
      } catch (err) { $('notice').textContent = err.message; }
    };
    row.append(remove);
    $('items').append(row);
  }
}
async function saveItem(kind, title, text, pdf) {
  if (savedItems.some(item=>item.kind===kind && item.title===title.trim()) &&
      !confirm('Replace the saved '+kind+' named '+title+'?')) return false;
  await libraryRequest('/library/save', {kind,title,text,pdf});
  await refreshLibrary();
  $('notice').textContent = 'Saved locally.';
  return true;
}
$('library').onclick = async () => {
  $('shelf').showModal();
  $('notice').textContent = '';
  try { await refreshLibrary(); } catch (err) { $('notice').textContent = err.message; }
};
$('close').onclick = () => $('shelf').close();
$('save').onclick = async () => {
  try {
    if (await saveItem('memory', $('title').value, $('note').value)) {
      $('title').value = $('note').value = '';
    }
  } catch (err) { $('notice').textContent = err.message; }
};
$('file').onchange = async () => {
  const file = $('file').files[0];
  if (!file) return;
  try {
    if (!/\.(txt|md|markdown|pdf)$/i.test(file.name) || file.size > 4000000)
      throw Error('Choose a PDF, text or Markdown file up to 4 MB.');
    $('notice').textContent = 'Indexing locally…';
    if (/\.pdf$/i.test(file.name)) {
      const pdf = await new Promise((resolve,reject)=>{
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(file);
      });
      if (!await saveItem('document',file.name,undefined,pdf)) $('notice').textContent = '';
      return;
    }
    const text = new TextDecoder('utf-8', {fatal:true}).decode(await file.arrayBuffer());
    if (!await saveItem('document',file.name,text)) $('notice').textContent = '';
  } catch (err) { $('notice').textContent = err.message; }
  finally { $('file').value = ''; }
};

let currentChat = null, archiveRows = [];
const historyHint = () => $('persist').checked ? hint : 'Temporary chat. New messages will not be saved.';
$('persist').onchange = () => {
  if (historyRows.length && $('persist').checked && !confirm('Save this whole conversation with the next reply?')) {
    $('persist').checked = false;
  }
  $('status').textContent = historyHint();
};

function storage(mode, operation) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('vidya-local', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('chats', {keyPath:'id'});
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      try {
        const tx = db.transaction('chats',mode);
        const req = operation(tx.objectStore('chats'));
        tx.oncomplete = () => resolve(req.result);
        tx.onabort = () => reject(tx.error);
      } catch (error) { reject(error); }
      finally { db.close(); }
    };
  });
}
async function saveChat() {
  const id = currentChat || crypto.randomUUID();
  const record = {id, model:model.id, rows:historyRows, updated:Date.now()};
  await storage('readwrite',store=>store.put(record));
  currentChat = id;
}

function displayArchive() {
  const key = $('filter').value.trim().toLowerCase();
  $('conversations').replaceChildren();
  const matches = archiveRows.filter(entry=>entry.rows.some(row=>row.content.toLowerCase().includes(key)));
  $('archiveStatus').textContent = matches.length ? '' : 'No conversations found.';
  for (const entry of matches) {
    const row = document.createElement('section');
    const title = document.createElement('strong');
    title.textContent = entry.rows[0].content.slice(0,90);
    const details = document.createElement('p');
    details.textContent = entry.model+' · '+new Date(entry.updated).toLocaleString();
    const resume = document.createElement('button');
    resume.textContent = 'Resume';
    resume.onclick = () => {
      if (!$('persist').checked && historyRows.length && !confirm('Leave this temporary conversation?')) return;
      $('clear').click();
      currentChat = entry.id;
      historyRows = entry.rows;
      for (const turn of historyRows) {
        const content = message(turn.role,turn.content);
        if (turn.sources) showSources(content,turn.sources);
      }
      $('archive').close();
      main.scrollTop = main.scrollHeight;
      $('input').focus();
    };
    const remove = document.createElement('button');
    remove.textContent = 'Delete';
    remove.onclick = async () => {
      if (!confirm('Delete this saved conversation?')) return;
      try {
        await storage('readwrite',store=>store.delete(entry.id));
        if (entry.id===currentChat) $('clear').click();
        archiveRows = archiveRows.filter(r=>r.id!==entry.id);
        displayArchive();
      } catch { $('archiveStatus').textContent = 'Could not delete conversation.'; }
    };
    row.append(title,details,resume,remove);
    $('conversations').append(row);
  }
}
$('dismiss').onclick = () => $('archive').close();
$('filter').oninput = displayArchive;
$('past').onclick = async () => {
  $('archive').showModal();
  $('filter').value = '';
  $('conversations').replaceChildren();
  $('archiveStatus').textContent = 'Loading…';
  try {
    archiveRows = await storage('readonly',store=>store.getAll());
    archiveRows.sort((a,b)=>b.updated-a.updated);
    displayArchive();
  } catch { $('archiveStatus').textContent = 'Browser history is unavailable.'; }
};
