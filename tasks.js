'use strict';
// The browser never requests automatic write, execution or control permissions.
let taskRun = null;
const modeHelp = {
  inspect:'Trace dependencies and related tests without editing or executing code.',
  code:'Review each file change and command. Commands can execute project code.',
  team:'Coordinate a planner, specialists and a reviewer. Inspect each proposed action.',
  computer:'Use an allowed app. Switch to the target window within five seconds of starting or approving. Move the pointer to the top-left corner to halt.'
};
$('taskMode').onchange = () => {
  const mode = $('taskMode').value;
  $('taskHelp').textContent = modeHelp[mode];
  $('taskPlanLabel').hidden=mode==='team';
  $('taskCheckLabel').hidden = !['team','code'].includes(mode);
};
$('tasks').onclick = () => {
  if (active || mediaBusy || taskRun) return;
  stopReading();
  $('taskMode').onchange();
  $('taskPanel').showModal();
};
$('taskClose').onclick = () => $('taskPanel').close();
$('taskPanel').oncancel = e => { if (taskRun) e.preventDefault(); };
function lockTask(on) {
  for (const key of ['taskMode','taskGoal','taskPlan','taskCheck','taskStart','taskClose']) $(key).disabled=on;
  $('taskStop').disabled=!on;
  $('requestBox').hidden=true;
}
function taskLine(line) {
  const box = $('taskEvents');
  box.textContent = (box.textContent+line+'\n').slice(-60000);
  box.scrollTop=box.scrollHeight;
}
async function focusDelay(run) {
  if (run.mode!=='computer') return;
  for (let i=5;i>0&&!run.stop;i--) {
    $('taskState').textContent='Switch to the target app · '+i+' s';
    await new Promise(r=>setTimeout(r,1000));
  }
}
async function stopTask(run) {
  run.stop=true;
  $('requestBox').hidden=true;
  $('taskState').textContent='Stopping at the next safe point…';
  if (run.id) {
    try { await libraryRequest('/cancel',{id:run.id}); }
    catch { $('taskState').textContent='Stop request failed. Retry Stop or halt the local server.'; }
  }
}
$('taskStop').onclick = () => { if (taskRun) void stopTask(taskRun); };
async function decide(allow) {
  const run=taskRun, id=run?.approval;
  if (!id || run.stop) return;
  run.approval=null;
  $('requestBox').hidden=true;
  if (allow) await focusDelay(run);
  if (run !== taskRun || run.stop) return;
  try {
    await libraryRequest('/agents/approve',{id,allow});
    if (run===taskRun && !run.approval) $('taskState').textContent='Working…';
  } catch { if (run===taskRun) await stopTask(run); }
}
$('acceptAction').onclick=()=>decide(true);
$('rejectAction').onclick=()=>decide(false);
function displayEvent(run, item) {
  if (!run.id) {
    run.id=item.run;
    if (run.stop) void stopTask(run);
  }
  if (item.type==='approval' && !run.stop) {
    run.approval=item.id;
    $('requestText').textContent=item.tool+' · '+item.risk+'\n'+JSON.stringify(item.args,null,2);
    $('requestBox').hidden=false;
    $('taskState').textContent='Waiting for your decision';
  } else if (item.type==='done') {
    run.done=true;
    $('taskToChat').disabled=!item.answer;
    $('taskToChat').onclick=()=>returnToChat($('taskPanel'),item.answer);
    $('taskState').textContent=item.stopped+' · '+item.steps+' steps';
    if (item.stats) {
      const s=item.stats;
      taskLine([s.attempts+' tool attempts', s.retries+' retries', s.denied+' denied',
        s.duplicates+' repeats blocked', s.invalid_batches+' invalid batches', s.failed+' failed or skipped'].join(' · '));
    }
    taskLine(item.answer || '');
    if (item.issues?.length) taskLine(item.issues.join('\n'));
    if (item.check) taskLine(item.check);
    if (item.diff) taskLine(item.diff);
  } else if (item.type!=='thought') {
    taskLine([item.role,item.type,item.tool,item.text].filter(Boolean).join(' · '));
  }
}
$('taskStart').onclick=async()=>{
  const task=$('taskGoal').value.trim();
  if (!task || taskRun) return;
  const mode=$('taskMode').value;
  const run=taskRun={mode};
  const body={mode:mode==='inspect'?'code':mode,read_only:mode==='inspect',plan:mode!=='team' && $('taskPlan').checked,task};
  if (['code','team'].includes(mode) && $('taskCheck').value.trim()) body.test=$('taskCheck').value.trim();
  $('taskToChat').disabled=true;
  lockTask(true);
  $('taskEvents').textContent='';
  try {
    await focusDelay(run);
    if (run.stop) { $('taskState').textContent='Cancelled before starting.'; return; }
    $('taskState').textContent='Working…';
    const response=await post('/agents/run',body);
    if (!response.ok) throw Error((await response.json()).error.message);
    const reader=response.body.getReader(), decoder=new TextDecoder();
    let pending='';
    while (true) {
      const {done,value}=await reader.read();
      if (done) break;
      pending+=decoder.decode(value,{stream:true});
      const lines=pending.split('\n');
      pending=lines.pop();
      for (const line of lines) if (line.trim()) displayEvent(run,JSON.parse(line));
    }
    if (!run.done) $('taskState').textContent='Task ended without a completion report. Check activity.';
  } catch (err) {
    if (run.id && !run.done) await stopTask(run);
    $('taskState').textContent=err.message;
  } finally { taskRun=null; lockTask(false); }
};
