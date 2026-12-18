'use strict';
// Loaded after chat.js. Raw media is transient and never enters the history store.
let mediaBusy = false, recording = null, playback = null;
const synth = window.speechSynthesis;

function stopReading() {
  if (!playback) return;
  playback.button.textContent = 'Read aloud';
  playback = null;
  synth.cancel();
}
function playReply(text, button) {
  const same = playback?.button === button;
  stopReading();
  if (same || !text.trim() || mediaBusy) return;
  const voices = synth?.getVoices().filter(voice=>voice.localService) || [];
  const voice = voices.find(v=>v.lang === navigator.language) ||
                voices.find(v=>v.lang.split('-')[0] === navigator.language.split('-')[0]) || voices[0];
  if (!voice) {
    $('status').textContent = 'No local speech voice available. Install a device voice and try again.';
    return;
  }
  const session = playback = {button};
  button.textContent = 'Stop reading';
  const units = text.match(/[\s\S]{1,180}(?:\s|$)|[\s\S]{1,180}/gu) || [];
  function next() {
    if (session !== playback) return;
    if (!units.length) { stopReading(); return; }
    const utterance = new SpeechSynthesisUtterance(units.shift());
    utterance.lang = voice.lang;
    utterance.voice = voice;
    utterance.onend = next;
    utterance.onerror = () => {
      if (session !== playback) return;
      stopReading();
      $('status').textContent = 'Local speech playback failed.';
    };
    session.utterance = utterance;
    synth.speak(utterance);
  }
  next();
}
$('aloud').onchange = () => { if (!$('aloud').checked) stopReading(); };
synth?.getVoices();

async function sendMedia(route, bytes, liveMode=false) {
  const response = await fetch((liveMode?'/live/':'/media/')+route, {
    method:'POST', headers:{...projectHeaders(),'Content-Type':'application/octet-stream'}, body:bytes
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error.message);
  return result.text;
}
function appendDraft(text) {
  const draft = [$('input').value.trim(),text].filter(Boolean).join('\n');
  if (draft.length > $('input').maxLength) throw Error('Shorten your draft before adding this text.');
  $('input').value = draft;
  $('input').focus();
}
function micLock(value) {
  mediaBusy = value;
  for (const key of ['input','send','clear','past','library','imageButton']) $(key).disabled = value;
  $('dictate').disabled = value;
  if (!value) {
    $('dictate').textContent = 'Dictate';
    $('dictate').classList.remove('recording');
    $('discard').hidden = true;
  }
}
async function pcm(blob) {
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const frames = Math.min(960000, Math.floor(decoded.duration*16000));
    if (frames < 1600) throw Error('Recording too short. Please try again.');
    const offline = new OfflineAudioContext(1,frames,16000);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const result = new DataView(new ArrayBuffer(frames*4));
    for (let i=0;i<frames;i++) result.setFloat32(i*4,Math.min(1,Math.max(-1,samples[i])),true);
    return result.buffer;
  } finally { await context.close(); }
}
function endRecording(discard) {
  if (!recording) return;
  recording.discard = discard;
  if (recording.recorder.state !== 'inactive') recording.recorder.stop();
  recording.stream.getTracks().forEach(t=>t.stop());
  $('dictate').disabled = true;
}
$('discard').onclick = () => endRecording(true);
$('dictate').onclick = async () => {
  if (recording) return endRecording(false);
  if (!capabilities.speech) { $('status').textContent='Enable dictation with --speech-model.'; return; }
  if (active || mediaBusy || !model) return;
  stopReading();
  micLock(true);
  let stream;
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
      throw Error('Microphone recording is unavailable in this browser.');
    stream = await navigator.mediaDevices.getUserMedia({audio:true});
    if (document.hidden) throw Error("Return to the tab to start recording.");
    const recorder = new MediaRecorder(stream);
    const job = recording = {stream,recorder,discard:false};
    const chunks = [];
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onerror = () => endRecording(true);
    recorder.onstop = async () => {
      clearTimeout(job.timer);
      stream.getTracks().forEach(t=>t.stop());
      recording = null;
      $('discard').hidden = true;
      $('dictate').disabled = true;
      try {
        if (job.discard) { $('status').textContent = 'Recording discarded.'; return; }
        $('status').textContent = 'Transcribing locally…';
        const data = await pcm(new Blob(chunks,{type:recorder.mimeType}));
        appendDraft(await sendMedia('transcribe',data));
        $('status').textContent = 'Review the transcript, then send.';
      } catch (err) { $('status').textContent = err.message; }
      finally { micLock(false); $('input').focus(); }
    };
    recorder.start();
    job.timer = setTimeout(()=>endRecording(false),60000);
    $('dictate').disabled = false;
    $('dictate').textContent = 'Finish dictation';
    $('dictate').classList.add('recording');
    $('discard').hidden = false;
    $('status').textContent = 'Recording · up to 60 seconds';
  } catch (err) {
    stream?.getTracks().forEach(t=>t.stop());
    recording = null;
    micLock(false);
    $('status').textContent = err.message;
  }
};
window.addEventListener('pagehide',()=>{endRecording(true);stopReading();});

let selectedFile = null, analysisText = '';
$('imageButton').onclick = () => {
  if (!capabilities.vision) { $('status').textContent='Enable image analysis with --vision-model.'; return; }
  if (active || mediaBusy || !model) return;
  stopReading();
  $('photo').showModal();
};
function resetResult() {
  analysisText = '';
  $('include').hidden = true;
  $('photoResult').textContent = '';
}
$('photoQuestion').oninput = resetResult;
$('photoClose').onclick = () => $('photo').close();
$('photo').oncancel = event => { if (mediaBusy) event.preventDefault(); };
$('photo').onclose = () => {
  $('picture').value = $('photoQuestion').value = '';
  $('preview').hidden = true;
  $('preview').width = 0;
  selectedFile = null;
  resetResult();
};
$('picture').onchange = async () => {
  const file = $('picture').files[0];
  selectedFile = null;
  resetResult();
  $('preview').hidden = true;
  if (!file) return;
  try {
    if (file.size > 7900000 || !['image/jpeg','image/png','image/webp'].includes(file.type))
      throw Error('Select a JPEG, PNG or WebP up to 7.9 MB.');
    const bitmap = await createImageBitmap(file);
    try {
      if (file !== $('picture').files[0]) return;
      if (bitmap.width*bitmap.height > 12000000) throw Error('Choose an image up to 12 megapixels.');
      const scale = Math.min(1,600/Math.max(bitmap.width,bitmap.height));
      const canvas = $('preview');
      canvas.width = Math.max(1,Math.round(bitmap.width*scale));
      canvas.height = Math.max(1,Math.round(bitmap.height*scale));
      canvas.getContext('2d').drawImage(bitmap,0,0,canvas.width,canvas.height);
      canvas.hidden = false;
      selectedFile = file;
    } finally { bitmap.close(); }
  } catch (err) { $('photoResult').textContent = err.message; }
};
$('analyze').onclick = async () => {
  if (!selectedFile) { $('photoResult').textContent='Choose an image first.'; return; }
  const controls = ['analyze','picture','photoQuestion','photoClose'];
  mediaBusy = true;
  controls.forEach(id=>$(id).disabled=true);
  resetResult();
  $('photoResult').textContent = 'Analyzing locally…';
  try {
    const question = new TextEncoder().encode($('photoQuestion').value);
    const length = new DataView(new ArrayBuffer(2));
    length.setUint16(0,question.length);
    analysisText = await sendMedia('image',new Blob([length,question,selectedFile]));
    $('photoResult').textContent = analysisText;
    $('include').hidden = false;
  } catch (err) { $('photoResult').textContent=err.message; }
  finally { mediaBusy=false; controls.forEach(id=>$(id).disabled=false); }
};
$('include').onclick = () => {
  try {
    appendDraft('Image analysis (unverified)\n'+analysisText);
    $('photo').close();
  } catch (err) { $('photoResult').textContent=err.message; }
};
fetch('/media').then(r=>r.json()).then(flags=>{
  capabilities = flags;
  for (const option of $('mode').options) {
    if (unavailable(option.value)) option.textContent+=' · Setup needed';
  }
  if (!active && $('mode').value!=='chat') chooseMode($('mode').value);
  $('dictate').disabled = $('imageButton').disabled = false;
}).catch(()=>{$('status').textContent='Local media settings unavailable.';});
