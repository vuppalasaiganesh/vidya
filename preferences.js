'use strict';
// Store only bounded aggregates. Scope to the current origin and project.
const preferences=(()=>{
  const styles=['Concise','Step-by-step','Detailed'];
  const groups=['code','writing','learning','general'];
  let key=null;
  function group(text) {
    const sample=text.slice(0,2048);
    if (/\b(code|debug|function|python|javascript|refactor|compile)\b/i.test(sample)) return 'code';
    if (/\b(write|draft|rewrite|summarize|email|letter)\b/i.test(sample)) return 'writing';
    if (/\b(explain|teach|learn|example|understand)\b/i.test(sample)) return 'learning';
    return 'general';
  }
  function read() {
    try {
      const data=JSON.parse(localStorage.getItem(key)||'{}');
      const scores={};
      for (const topic of groups) {
        scores[topic]=styles.map((_,i)=>{
          const n=data.scores?.[topic]?.[i];
          return Number.isFinite(n) && n>=0 && n<=10 ? n : 0;
        });
      }
      return {enabled:data.enabled===true,scores};
    } catch { return null; }
  }
  function preferred(row) {
    const best=Math.max(...row);
    return best>=1.75 && row.filter(n=>best-n<.5).length===1 ? styles[row.indexOf(best)] : '';
  }
  function display() {
    const data=read(), enabled=document.getElementById('usePreferences');
    const label=document.getElementById('preferenceSummary');
    enabled.checked=!!data?.enabled;
    if (!data) { label.textContent='Browser preference storage unavailable.'; return; }
    const report=groups.map(g=>[g,preferred(data.scores[g])]).filter(pair=>pair[1]);
    label.textContent=!data.enabled?'Learning paused.':!document.getElementById('persist').checked?
      'Paused for temporary chats.':report.map(pair=>pair.join(' · ')).join(' / ')||
      'Choose a style for two saved replies to establish a preference.';
  }
  function save(data) {
    try { localStorage.setItem(key,JSON.stringify(data)); display(); }
    catch { document.getElementById('preferenceSummary').textContent='Could not save preferences.'; }
  }
  function init(project) {
    key='vidya-style-v1-'+(project||'local');
    document.getElementById('usePreferences').onchange=e=>{
      const data=read();
      if (data) save({...data,enabled:e.target.checked});
      else display();
    };
    document.getElementById('forgetPreferences').onclick=()=>{
      try { localStorage.removeItem(key); display(); }
      catch { document.getElementById('preferenceSummary').textContent='Could not reset preferences.'; }
    };
    document.getElementById('persist').addEventListener('change',display);
    display();
  }
  function choose(text,selected,persist) {
    if (!key || !persist || text.startsWith('/')) return {style:selected};
    const data=read();
    if (!data?.enabled) return {style:selected};
    const topic=group(text);
    return {style:selected||preferred(data.scores[topic]),topic,selected};
  }
  function learn(choice) {
    if (!choice?.topic || !styles.includes(choice.selected)) return;
    const data=read();
    if (!data?.enabled) return;
    data.scores[choice.topic]=data.scores[choice.topic].map(
      (value,i)=>.85*value+Number(styles[i]===choice.selected));
    save(data);
  }
  return {init,choose,learn};
})();
