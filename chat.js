'use strict';
const $ = id => document.getElementById(id);
const main = document.querySelector('main');
const form = document.querySelector('form');
const hint = 'Messages stay in this tab. Reloading clears the conversation.';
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
    row.append(copy);
  }
  $('thread').append(row);
  main.scrollTop = main.scrollHeight;
  return content;
}

function busy(on) {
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
    model: model.id, messages, temperature: Number($('temp').value), stream: true,
    max_tokens: Math.min(512, model.context)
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
    historyRows = [...messages, {role:'assistant', content:reply.textContent}];
    $('status').textContent = job.stopped ? 'Stopped. Partial reply retained.' :
      job.reason === 'length' ? 'Reply reached the token limit.' : hint;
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
  historyRows = [];
  $('thread').replaceChildren();
  $('intro').hidden = false;
  $('input').value = '';
  $('status').textContent = hint;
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
  $('model').textContent = model.id+' · '+model.precision.toUpperCase()+' · CPU';
  busy(false);
  $('input').focus();
}).catch(() => $('status').textContent = 'Unable to connect to the local model.');
