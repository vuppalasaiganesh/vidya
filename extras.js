'use strict';
let artURL = null;
$('artButton').onclick = () => {
  if (!active && !mediaBusy) $('artBox').showModal();
};
$('closeArt').onclick = () => $('artBox').close();
$('artBox').oncancel = event => { if (mediaBusy) event.preventDefault(); };
$('artBox').onclose = () => {
  if (artURL) URL.revokeObjectURL(artURL);
  artURL = null;
  $('artPreview').removeAttribute('src');
  $('downloadArt').removeAttribute('href');
  $('artPreview').hidden = $('downloadArt').hidden = true;
  $('artStatus').textContent = $('artPrompt').value = '';
};
$('draw').onclick = async () => {
  const prompt = $('artPrompt').value.trim();
  if (!prompt || mediaBusy) return;
  mediaBusy = $('draw').disabled = $('closeArt').disabled = $('artPrompt').disabled = true;
  $('artStatus').textContent = 'Generating on this computer…';
  try {
    const response = await post('/art', {prompt});
    if (!response.ok) throw Error((await response.json()).error.message);
    const image = await response.blob();
    if (artURL) URL.revokeObjectURL(artURL);
    artURL = URL.createObjectURL(image);
    $('artPreview').src = $('downloadArt').href = artURL;
    $('artPreview').hidden = $('downloadArt').hidden = false;
    $('artStatus').textContent = 'Save the image before closing.';
  } catch (error) { $('artStatus').textContent = error.message; }
  finally { mediaBusy = $('draw').disabled = $('closeArt').disabled = $('artPrompt').disabled = false; }
};
function correctAnswer(prompt, answer) {
  $('allowKaggle').checked = false;
  $('gap').value = 'other';
  $('correctPrompt').value = prompt;
  $('correctAnswer').value = answer;
  $('feedbackStatus').textContent = '';
  $('correction').showModal();
}
$('closeCorrection').onclick = () => $('correction').close();
$('approve').onclick = async () => {
  $('forgetCorrection').disabled = $('approve').disabled = true;
  try {
    await libraryRequest('/feedback', {prompt:$('correctPrompt').value,
      answer:$('correctAnswer').value, approved:true,
      kaggle:$('allowKaggle').checked ? $('gap').value : null});
    $('correction').close();
    $('status').textContent = 'Correction saved locally. Enable Corrections to reuse it.';
  } catch (error) { $('feedbackStatus').textContent = error.message; }
  finally { $('forgetCorrection').disabled = $('approve').disabled = false; }
};

$('forgetCorrection').onclick = async () => {
  if (!confirm('Remove this saved correction? Previous exports and chat history will remain.')) return;
  $('forgetCorrection').disabled = $('approve').disabled = true;
  try {
    const result = await libraryRequest('/feedback/forget', {prompt:$('correctPrompt').value});
    $('feedbackStatus').textContent = result.deleted ? 'Correction deleted.' : 'No matching correction.';
  } catch (error) { $('feedbackStatus').textContent = error.message; }
  finally { $('forgetCorrection').disabled = $('approve').disabled = false; }
};
