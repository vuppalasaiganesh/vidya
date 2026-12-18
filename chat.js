'use strict';
const $ = id => document.getElementById(id);
const main = document.querySelector('main');
const form = document.querySelector('form');
const hint = 'Chats are saved in this browser. Open History to resume.';
let historyRows = [], model, active = null;
let capabilities = {speech:false, vision:false};

function message(role, text, pinned=false) {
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
  const branch=document.createElement('button');
  branch.textContent=role==='user'?'Edit in new chat':'Retry in new chat';
  branch.onclick=()=>branchFrom(row,role);
  row.append(branch);
  if (role==='user') {
    const pin=document.createElement('button');
    const update=on=>{
      pin.textContent=on?'Unpin exchange':'Pin exchange';
      pin.setAttribute('aria-pressed',String(on));
    };
    update(pinned);
    pin.onclick=async ()=>{
      if (active || mediaBusy) return;
      const entry=historyRows[[...$('thread').children].indexOf(row)];
      if (!entry) return;
      entry.pinned=!entry.pinned;
      update(entry.pinned);
      if (entry.pinned) {
        $('trim').checked=$('smart').checked=true;
        $('status').textContent='Smart context will prioritize this exchange when space allows.';
      } else $('status').textContent='Exchange unpinned.';
      if ($('persist').checked && currentChat) {
        try { await saveChat(false); }
        catch { $('status').textContent='Pin changed for this session only.'; }
      }
    };
    row.append(pin);
  }
  $('thread').append(row);
  main.scrollTop = main.scrollHeight;
  return content;
}

function busy(on) {
  for (const key of ['trim','smart','verify','predict','ground','styleChoice','usePreferences','forgetPreferences','exportChat','mode','talk','effort','audit','memory','corrections','documents','tools','library','past','persist','artButton','agent','review']) $(key).disabled = on;
  $('clear').disabled = $('temp').disabled = $('input').disabled = on;
  $('send').textContent = on ? 'Stop' : 'Send ↑';
  $('send').disabled = false;
}
function projectHeaders() {
  return model?.project_key ? {'X-Vidya-Project':model.project_key} : {};
}
const post = (path, body) => fetch(path, {
  method: 'POST', headers: {...projectHeaders(),'Content-Type': 'application/json'}, body: JSON.stringify(body)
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
  const smart=$('trim').checked && $('smart').checked;
  const pins=[];
  let turns=messages.map(({role,content})=>({role,content}));
  job.omitted=job.missed=0;
  if ($('trim').checked) {
    // Reserve request bytes for pins first, then reconstruct chronological indices.
    let bytes=new Blob([JSON.stringify(turns.at(-1))]).size;
    const chosen=new Set();
    let pinned=0;
    for (const priority of smart ? [true,false] : [false]) {
      for (let i=turns.length-3;i>=0;i-=2) {
        if (smart && !!messages[i].pinned!==priority) continue;
        const size=new Blob([JSON.stringify(turns.slice(i,i+2))]).size;
        if (bytes+size>(model.sparse?15000000:235000) || (priority && pinned>=32)) {
          if (!smart) break;
          if (priority) job.missed++;
          continue;
        }
        chosen.add(i);
        if (priority) pinned++;
        bytes+=size;
      }
    }
    const packed=[];
    for (let i=0;i<turns.length-1;i+=2) {
      if (!chosen.has(i)) { job.omitted++; continue; }
      if (smart && messages[i].pinned) pins.push(packed.length/2);
      packed.push(turns[i],turns[i+1]);
    }
    packed.push(turns.at(-1));
    turns=packed;
  }
  job.preference=preferences.choose(messages.at(-1).content,$('styleChoice').value,$('persist').checked);
  const style=job.preference.style;
  if (style) turns.unshift({role:'system',content:'Preferred reply style is '+style+'. Follow the requested format.'});
  const response = await post('/v1/chat/completions', {
    model: model.id, messages:turns, temperature: Number($('temp').value), stream: true,
    max_tokens: Math.min(512, model.context),
    vidya: {smart, pins, verify:$('verify').checked, predict:$('predict').checked, trim:$('trim').checked, ground:$('ground').checked, effort:$('effort').value, audit:$('audit').checked, corrections:$('corrections').checked, memory:$('memory').checked, documents:$('documents').checked, tools:$('tools').checked, agent:$('agent').checked, review:$('review').checked}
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
        job.context=part.vidya_context;
        job.missed+=job.context?.missed_pins.length||0;
        job.omitted+=part.vidya_omitted||0;
        if (job.stopped) void cancel(job);
      }
      if (part.vidya_stage && !job.stopped) $('status').textContent=part.vidya_stage+'…';
      if (part.vidya_effort) {
        job.effort=part.vidya_effort;
        if (!job.stopped) $('status').textContent='Writing the answer…';
      }
      if (part.vidya_sources) { job.sources = part.vidya_sources; showSources(reply, job.sources); }
      if (part.vidya_verification) {
        job.verification=part.vidya_verification;
        showVerification(reply.parentElement,job.verification);
      }
      if (part.vidya_speculation) job.speculation=part.vidya_speculation;
      if (part.vidya_suggestions) job.suggestions=part.vidya_suggestions;
      if (part.vidya_audit) {
        job.audit = part.vidya_audit;
        showAudit(reply.parentElement,job.audit);
      }
      const choice = part.choices[0];
      if (choice.finish_reason) job.reason = choice.finish_reason;
      if (choice.delta.content) {
        job.first ??= performance.now();
        const follow = main.scrollHeight-main.scrollTop-main.clientHeight < 90;
        if (!reply.firstChild) reply.append(document.createTextNode(''));
        reply.firstChild.appendData(choice.delta.content);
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
  if (!model) return;
  if ($('mode').value !== 'chat') return routeDraft($('mode').value,content);
  if (!content) return;
  if (/^\/(?:read|web|research)(?:\s|$)/.test(content)) {
    if (!confirm('This command sends the query or address to the public web. Continue?')) return;
  } else if ($('ground').checked && !confirm('Allow this question to be sent to Wikipedia?')) return;
  clearSuggestions();
  const job = active = {stopped:false,started:performance.now()};
  const messages = [...historyRows, {role:'user', content}];
  const question = message('user',content);
  const reply = message('assistant','');
  $('input').value = '';
  $('status').textContent = 'Generating on this computer…';
  busy(true);
  try {
    await stream(job,messages,reply);
    if (!reply.textContent.trim()) throw Error(job.stopped ? 'Stopped.' : 'No text returned. Try another prompt.');
    historyRows = [...messages, {role:'assistant', content:reply.textContent, sources:job.sources, audit:job.audit, verification:job.verification, effort:job.effort}];
    $('status').textContent = job.stopped ? 'Stopped. Partial reply retained.' :
      job.reason === 'length' ? 'Reply reached the token limit.' : historyHint();
    if (job.first && !job.stopped) {
      const timing=document.createElement('small');
      timing.textContent='First text '+((job.first-job.started)/1000).toFixed(2)+' s · Total '+
        ((performance.now()-job.started)/1000).toFixed(2)+' s · Prompt batch '+model.prefill;
      if (job.speculation) {
        const {accepted,proposed}=job.speculation;
        timing.textContent+=' · '+accepted+'/'+proposed+' draft tokens matched';
      }
      reply.parentElement.append(timing);
    }
    if (job.preference?.style && !job.preference.selected && job.preference.topic) {
      $('status').textContent+=' Applied learned style · '+job.preference.style+'.';
    }
    if (job.omitted) $('status').textContent+=' '+job.omitted+' older exchanges left out of the model context.';
    if (job.context?.recalled) $('status').textContent+=' Recalled '+job.context.recalled+' earlier exchanges.';
    if (job.missed) $('status').textContent+=' '+job.missed+' pins did not fit.';
    if (job.verification?.flagged) $('status').textContent+=' Review the independent checks.';
    if (!job.stopped && job.suggestions?.length) showSuggestions(reply.parentElement,job.suggestions);
    if (job.effort) showEffort(reply,job.effort);
    if (job.audit?.flagged) $('status').textContent+=' Review the evidence warnings.';
    if ($('aloud').checked && !job.stopped) {
      try { playReply(reply.textContent,reply.parentElement.querySelector('.readReply')); }
      catch { $('status').textContent = 'Local speech playback unavailable.'; }
    }
    if ($('persist').checked) {
      try {
        await saveChat();
        if (!job.stopped && job.reason==='stop') preferences.learn(job.preference);
      }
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
  chatTitle='';
  historyRows = [];
  $('thread').replaceChildren();
  $('intro').hidden = false;
  $('input').value = '';
  chooseMode('chat');
  $('status').textContent = historyHint();
  $('input').focus();
};
function branchFrom(row,role) {
  if (active || mediaBusy) return;
  const index=[...$('thread').children].indexOf(row)-(role==='assistant'?1:0);
  if (index<0 || !historyRows[index]) return;
  if ((!$('persist').checked || $('input').value.trim() || !currentChat) &&
      !confirm('Branch here? Unsaved later messages and your current draft will be left behind.')) return;
  stopReading();
  const text=historyRows[index].content;
  clearSuggestions();
  historyRows=historyRows.slice(0,index);
  currentChat=null;
  chatTitle='';
  while ($('thread').children.length>index) $('thread').lastChild.remove();
  $('intro').hidden=!!index;
  $('input').value=text;
  chooseMode('chat');
  $('status').textContent='New branch. Review the message before sending. The saved original stays in History.';
}
$('exportChat').onclick=()=>{
  if (!historyRows.length || active) return;
  const text=historyRows.map(r=>(r.role==='assistant'?'Vidya':'You')+'\n'+r.content).join('\n\n');
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));
  link.download='vidya-conversation.txt';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
document.addEventListener('keydown',e=>{
  if (document.querySelector('dialog[open]') || mediaBusy) return;
  if (e.key==='Escape' && active) { e.preventDefault(); void cancel(active); }
  if (!active && (e.metaKey || e.ctrlKey) && e.key.toLowerCase()==='k') {
    e.preventDefault(); $('past').click(); $('filter').focus();
  }
});
function showEffort(content,info) {
  const note=document.createElement('small');
  note.className='effortNote';
  const outcome=info.applied?'Used a draft':info.fallback?'Direct answer · '+info.fallback:'Direct answer';
  note.textContent=outcome+(info.passes?' · '+info.passes+(info.passes===1?' extra pass · ':' extra passes · ')+info.extra_tokens+' tokens':'');
  content.parentElement.append(note);
}
function clearSuggestions() {
  $('thread').querySelector('.suggestions')?.remove();
}
$('predict').onchange=clearSuggestions;

function showSuggestions(container,items) {
  const panel=document.createElement('section');
  panel.className='suggestions';
  panel.setAttribute('aria-label','Suggested follow-up drafts');
  for (const item of items) {
    const button=document.createElement('button');
    button.type='button';
    button.textContent=item.title;
    button.title=item.draft;
    button.onclick=()=>{
      if (active || mediaBusy || !$('predict').checked) return;
      if ($('input').value.trim() && !confirm('Replace your current draft?')) return;
      chooseMode('chat');
      $('input').value=item.draft;
      $('status').textContent='Review or edit this suggestion before sending.';
      clearSuggestions();
    };
    panel.append(button);
  }
  const dismiss=document.createElement('button');
  dismiss.type='button';
  dismiss.textContent='Dismiss';
  dismiss.onclick=clearSuggestions;
  panel.append(dismiss);
  container.append(panel);
}

function showVerification(container,report) {
  const panel=document.createElement('details'), title=document.createElement('summary');
  panel.className='audit '+(report.flagged?'review':report.truncated?'incomplete':'');
  title.textContent=report.checked ?
    'Independent checks · '+report.checked+' checked · '+report.flagged+' flagged' :
    'No supported claims to check independently';
  const note=document.createElement('p');
  note.textContent=({review:'Review conflicting or failed checks.',partial:'Only part of this answer was assessed.',
    limited:'Only recognized claims were checked.',unassessed:'No eligible claims found.'}[report.uncertainty]||'')+
    ' Checks arithmetic, weekdays and figures. Matching text cannot establish truth.'+
    (report.truncated?' Partial check.':'')+
    (report.checked>report.findings.length?' Showing 12 results, warnings first.':'');
  panel.append(title,note);
  for (const item of report.findings) {
    const line=document.createElement('p');
    line.textContent=item.kind+' · '+item.claim+' — '+(item.issue||'Matches this check');
    panel.append(line);
  }
  container.append(panel);
}

function showAudit(container, report) {
  const panel=document.createElement('details'), title=document.createElement('summary');
  panel.className='audit '+report.state;
  title.textContent=({
    no_evidence:'No supporting evidence supplied',
    incomplete:'Evidence check incomplete',
    review:'Review '+report.flagged+' flagged passage'+(report.flagged===1?'':'s'),
    no_flags:'No obvious mismatches detected'
  })[report.state];
  panel.append(title);
  panel.setAttribute('aria-label','Evidence review');
  const note=document.createElement('p');
  note.textContent=report.sources+' references · '+report.sentences+' passages checked. '+
    'Text matching can miss errors and flag correct paraphrases.'+
    (report.truncated?' Only part of the reply was checked.':'')+
    (report.flagged>report.issues.length?' Showing the first 12 warnings.':'');
  panel.append(note);
  for (const issue of report.issues) {
    const claim=document.createElement('blockquote'), reason=document.createElement('div');
    claim.textContent=issue.claim;
    reason.textContent=issue.reasons.join(' · ');
    panel.append(claim,reason);
  }
  container.append(panel);
}

const destinations={
  conversation:['voiceText','Talk or type privately. Add a camera or screen only when needed.'],
  research:['brief','Review search queries before sending them online. Requires --web.'],
  draft:['brief','Review your brief, choose a format and edit the result in Studio.'],
  live:['liveQuestion','Review a question before sharing a camera or screen. Requires --vision-model.'],
  art:['artPrompt','Review your prompt before local image generation. Requires --art-model.'],
  photo:['photoQuestion','Choose an image for local analysis. Requires --vision-model.'],
  inspect:['taskGoal','Review a read-only inspection task. Requires --workspace.'],
  code:['taskGoal','Review a coding task and optional test command. Requires --workspace.'],
  team:['taskGoal','Review a team task and its checks. Requires --workspace.'],
  computer:['taskGoal','Review a desktop task before starting. Requires --computer.']
};
function unavailable(mode) {
  const flag={research:'research',inspect:'workspace',code:'workspace',team:'workspace',
    computer:'computer',photo:'vision',art:'art',live:'vision'}[mode];
  return flag && capabilities[flag]===false;
}
function chooseMode(mode) {
  $('mode').value=mode;
  $('modeHelp').hidden=mode==='chat';
  $('modeHelp').textContent=(unavailable(mode)?'Not configured. ':'')+(destinations[mode]?.[1] || '');
  $('input').placeholder=mode==='chat'?'Message Vidya…':'Describe what you need…';
  $('send').textContent=mode==='chat'?'Send ↑':'Continue →';
  $('effort').disabled=$('audit').disabled=mode!=='chat';
  $('input').focus();
}
$('mode').onchange=()=>chooseMode($('mode').value);
$('settingsToggle').onclick=()=>{
  $('settings').hidden=!$('settings').hidden;
  $('settingsToggle').setAttribute('aria-expanded',String(!$('settings').hidden));
};
for (const button of document.querySelectorAll('#ideas button')) {
  button.onclick=()=>{if (!active && !mediaBusy) chooseMode(button.dataset.mode);};
}
function routeDraft(mode,text) {
  if (active || mediaBusy || taskRun || reportRun) return;
  if (unavailable(mode)) {
    $('status').textContent='Enable the required option when starting chat.py. Your draft is still here.';
    return;
  }
  const [field]=destinations[mode], target=$(field);
  if (text.length>target.maxLength) {
    $('status').textContent='Shorten the draft to '+target.maxLength+' characters for this tool.';
    return;
  }
  const previous=field==='brief'?target.dataset[mode]:target.value;
  if (text && previous && text!==previous && !confirm('Replace the previous text in this tool?')) return;
  let dialog;
  if (mode==='conversation') {
    openConversation();
    dialog=$('conversation');
  } else if (field==='taskGoal') {
    $('taskMode').value=mode;
    $('tasks').click();
    dialog=$('taskPanel');
  } else if (mode==='art' || mode==='photo') {
    $(mode==='art'?'artButton':'imageButton').click();
    dialog=$(mode==='art'?'artBox':'photo');
  } else {
    openStudio();
    chooseStudio(mode);
    dialog=$('studio');
  }
  if (!dialog.open) return;
  if (text) {
    target.value=text;
    target.dispatchEvent(new Event('input'));
    $('input').value='';
  }
  chooseMode('chat');
  target.focus();
}
function returnToChat(dialog, text) {
  if (!text.trim() || active || mediaBusy || taskRun || reportRun) return;
  if (/^\s*\//.test(text)) text='Imported text\n'+text;
  try { appendDraft(text); }
  catch (err) { alert(err.message); return; }
  dialog.close();
  chooseMode('chat');
  $('status').textContent='Review the imported text before sending.';
}
fetch('/v1/models').then(r => r.json()).then(({data}) => {
  model = data[0];
  preferences.init(model.project_key);
  $('projectFiles').hidden=!model.exchange;
  if (model.project) document.title=model.project+' · Vidya';
  $('model').textContent = (model.project?model.project+' · ':'')+model.id+(model.sparse?' · Sparse 1M':'')+' · '+model.precision.toUpperCase()+' · '+(model.device==='mps'?'Metal':model.device.toUpperCase())+(model.semantic?' · Hybrid search':'');
  busy(false);
  chooseMode($('mode').value);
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
  const response = await (body ? post(path, body) : fetch(path, {headers:projectHeaders()}));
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

let currentChat = null, archiveRows = [], chatTitle='';
const historyHint = () => $('persist').checked ? hint : 'Temporary chat. New messages will not be saved.';
$('persist').onchange = () => {
  if (historyRows.length && $('persist').checked && !confirm('Save this whole conversation with the next reply?')) {
    $('persist').checked = false;
  }
  $('status').textContent = historyHint();
};

function storage(mode, operation) {
  return new Promise((resolve, reject) => {
    if (!model) return reject(Error('Wait for Vidya to connect.'));
    const open = indexedDB.open(model.project_key?'vidya-project-'+model.project_key:'vidya-local', 1);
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
async function saveChat(activate=true) {
  const id = currentChat || crypto.randomUUID();
  const record = {id, title:chatTitle, model:model.id, rows:historyRows, updated:Date.now()};
  await storage('readwrite',store=>store.put(record));
  if (activate) currentChat = id;
}

function displayArchive() {
  const key = $('filter').value.trim().toLowerCase();
  $('conversations').replaceChildren();
  const matches = archiveRows.filter(entry=>(entry.title||"").toLowerCase().includes(key) || entry.rows.some(row=>row.content.toLowerCase().includes(key)));
  $('archiveStatus').textContent = matches.length ? '' : 'No conversations found.';
  for (const entry of matches) {
    const row = document.createElement('section');
    const title = document.createElement('strong');
    title.textContent = entry.title || entry.rows[0].content.slice(0,90);
    const rename=document.createElement('button');
    rename.textContent='Rename';
    rename.onclick=async()=>{
      const value=prompt('Conversation title',title.textContent);
      if (!value?.trim()) return;
      const updated={...entry,title:value.trim().slice(0,100)};
      try {
        await storage('readwrite',store=>store.put(updated));
        entry.title=updated.title;
        if (entry.id===currentChat) chatTitle=entry.title;
        displayArchive();
      } catch { $('archiveStatus').textContent='Could not rename conversation.'; }
    };
    const details = document.createElement('p');
    details.textContent = entry.model+' · '+new Date(entry.updated).toLocaleString();
    const resume = document.createElement('button');
    resume.textContent = 'Resume';
    resume.onclick = () => {
      if (!$('persist').checked && historyRows.length && !confirm('Leave this temporary conversation?')) return;
      $('clear').click();
      currentChat = entry.id;
      chatTitle=entry.title||'';
      historyRows = entry.rows;
      for (const turn of historyRows) {
        const content = message(turn.role,turn.content,turn.pinned);
        if (turn.verification) showVerification(content.parentElement,turn.verification);
        if (turn.sources) showSources(content,turn.sources);
        if (turn.audit) showAudit(content.parentElement,turn.audit);
        if (turn.effort) showEffort(content,turn.effort);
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
    row.append(title,details,resume,rename,remove);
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
