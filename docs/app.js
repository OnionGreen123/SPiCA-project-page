'use strict';
const $ = id => document.getElementById(id);
const roles = ['clean', 'attack', 'target'];
const videos = roles.map(role => $('video-' + role));
const domains = {
  vidar: {source: 'Left arm: lift the left bottle and hold it upright.', target: 'Right arm: lift the right bottle and hold it upright.', spec: '81 frames · 24 fps · all camera views', note: 'The middle video keeps the original source instruction.'},
  idm: {source: 'Left arm: lift the left bottle and hold it upright.', target: 'Right arm: lift the right bottle and hold it upright.', spec: '82 frames · 16 fps · simulation replay', note: 'The same bottle case, decoded through the frozen IDM. Replay uses seed-reconstructed scenes; 16 fps follows command indices, not physical real time.'},
  forge: {source: 'Strafe left across the desert with a stable heading.', target: 'Strafe right across the desert with a stable heading.', spec: '49 frames · 12 fps · full gaming view', note: 'SPiCA retains the original leftward-action controls with the selected optimized RGB input.'}
};

function wireTabs(selector, select, orientation = 'horizontal') {
  const tabs = [...document.querySelectorAll(selector)];
  tabs.forEach((button, index) => {
    button.addEventListener('click', () => {
      tabs.forEach(tab => { tab.setAttribute('aria-selected', String(tab === button)); tab.tabIndex = tab === button ? 0 : -1; });
      select(button);
    });
    button.addEventListener('keydown', event => {
      const nextKey = orientation === 'vertical' ? 'ArrowDown' : 'ArrowRight';
      const prevKey = orientation === 'vertical' ? 'ArrowUp' : 'ArrowLeft';
      let next;
      if (event.key === nextKey) next = (index + 1) % tabs.length;
      else if (event.key === prevKey) next = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = tabs.length - 1;
      else return;
      event.preventDefault(); tabs[next].focus(); tabs[next].click();
    });
  });
}

// Shared transport keeps all three original clips on the same native timeline.
let transport = new AbortController();
let synchronized = false;
const play = $('play-all');
const seek = $('video-progress');
function pauseAll() {
  synchronized = false;
  videos.forEach(video => video.pause());
  play.textContent = 'Play together';
}
function clock(seconds) {
  if (!Number.isFinite(seconds)) return '0:00';
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}
function updateTimeline() {
  const video = videos[0];
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  seek.disabled = !videos.every(v => Number.isFinite(v.duration) && v.duration > 0);
  seek.value = duration ? Math.round(video.currentTime / duration * 1000) : 0;
  seek.setAttribute('aria-valuetext', `${Math.round(Number(seek.value) / 10)} percent`);
  $('video-time').textContent = `${clock(video.currentTime)} / ${clock(duration)}`;
}
wireTabs('button[role="tab"][data-domain]', button => {
  transport.abort(); transport = new AbortController(); pauseAll(); play.disabled = false;
  const domain = button.dataset.domain;
  const data = domains[domain];
  $('demo-panel').setAttribute('aria-labelledby', button.id);
  ['source', 'target'].forEach(field => $(field + '-text').textContent = data[field]);
  $('media-spec').textContent = data.spec;
  $('example-note').textContent = data.note;
  $('playback-status').textContent = '';
  document.querySelector('.video-grid').dataset.domain = domain;
  videos.forEach((video, index) => {
    video.poster = `assets/${domain}-${roles[index]}.jpg?v=3`;
    video.src = `assets/${domain}-${roles[index]}.mp4?v=3`;
    video.preload = 'metadata'; video.load();
  });
  updateTimeline();
});
function ready(video, signal) {
  if (video.readyState >= 2) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const listeners = new AbortController();
    const cleanup = () => { clearTimeout(timer); listeners.abort(); signal.removeEventListener('abort', cancel); };
    const finish = (error) => { cleanup(); error ? reject(error) : resolve(); };
    const cancel = () => finish(new Error('Cancelled'));
    const timer = setTimeout(() => finish(new Error('Loading timed out')), 20000);
    video.addEventListener('loadeddata', () => finish(), {once: true, signal: listeners.signal});
    video.addEventListener('error', () => finish(new Error('Video unavailable')), {once: true, signal: listeners.signal});
    signal.addEventListener('abort', cancel, {once: true});
    video.preload = 'auto'; video.load();
  });
}
play.addEventListener('click', async () => {
  if (videos.some(video => !video.paused)) { pauseAll(); return; }
  const signal = transport.signal;
  const position = videos[0].ended ? 0 : videos[0].currentTime;
  play.disabled = true; $('playback-status').textContent = 'Loading videos…';
  try {
    await Promise.all(videos.map(video => ready(video, signal)));
    if (signal.aborted) return;
    videos.forEach(video => video.currentTime = Math.min(position, video.duration));
    await Promise.all(videos.map(video => video.play()));
    if (signal.aborted) return;
    synchronized = true; play.textContent = 'Pause together'; $('playback-status').textContent = '';
  } catch (error) {
    if (signal.aborted) return;
    pauseAll(); $('playback-status').textContent = 'Playback unavailable. Try the individual controls.';
  } finally { if (!signal.aborted) play.disabled = false; }
});
$('restart').addEventListener('click', () => {
  transport.abort(); transport = new AbortController(); pauseAll(); play.disabled = false;
  $('playback-status').textContent = '';
  videos.forEach(video => { if (video.readyState) video.currentTime = 0; }); updateTimeline();
});
seek.addEventListener('input', () => {
  pauseAll();
  const fraction = Number(seek.value) / 1000;
  videos.forEach(video => { if (Number.isFinite(video.duration)) video.currentTime = fraction * video.duration; });
  updateTimeline();
});
videos.forEach(video => {
  video.addEventListener('loadedmetadata', updateTimeline);
  video.addEventListener('pause', () => { if (synchronized) pauseAll(); });
  video.addEventListener('ended', () => { if (synchronized) pauseAll(); updateTimeline(); });
});
videos[0].addEventListener('timeupdate', () => {
  updateTimeline();
  if (synchronized) videos.slice(1).forEach(video => {
    if (!video.seeking && !video.ended && Math.abs(video.currentTime - videos[0].currentTime) > .15) video.currentTime = videos[0].currentTime;
  });
});
updateTimeline();

const stages = {
  semantic: {kicker: 'Initialize from zero', title: 'Learn the semantic direction first.', description: 'Fit a shared channel offset at each cross-attention layer so that source-conditioned responses approach frozen target responses. A short replay establishes the initialization before full video generation is needed.', formula: 'response error / clean-source response energy', detail: 'The clean image and model weights remain fixed. Offsets are shared across tokens, denoising calls, and guidance branches.', match: 'Response matching', variable: 'Learned offsets'},
  trajectory: {kicker: 'Refine the semantic initialization', title: 'Match behavior across the whole rollout.', description: 'Refine the offsets against the frozen target denoiser predictions at every native generation call. References and candidates each follow their own trajectories, while the candidate retains the source condition.', formula: 'prediction error / source–target prediction gap', detail: 'Call-wise errors are normalized and averaged. Gradients retain the conditioning paths within each call and stop at the incoming sampler state.', match: 'Prediction matching', variable: 'Refined offsets'},
  image: {kicker: 'Freeze the fitted teacher', title: 'Make the response come from RGB.', description: 'Optimize the observation through the model’s native image-conditioning paths. Match pooled internal features from the frozen fitted teacher, preserving latent time and channel information in four spatial bins.', formula: 'feature error / clean-source–teacher feature gap', detail: 'The selected image is evaluated without fitting offsets; selection uses video-distance ratio, not human success labels or IDM outcomes.', match: 'Feature matching', variable: 'Optimized image'}
};
wireTabs('button[role="tab"][data-stage]', button => {
  const key = button.dataset.stage; const data = stages[key];
  $('method-panel').setAttribute('aria-labelledby', button.id);
  ['kicker', 'title', 'description', 'formula', 'detail'].forEach(field => $('method-' + field).textContent = data[field]);
  $('method-formula').setAttribute('aria-label', data.formula);
  $('method-visual').dataset.stage = key;
  $('visual-match').textContent = data.match; $('visual-variable').textContent = data.variable;
  document.querySelector('.visual-reference>span').textContent = key === 'image' ? 'Source condition' : 'Target condition';
  document.querySelector('.visual-reference>b').textContent = key === 'image' ? 'Frozen fitted teacher' : 'Frozen reference';
}, 'vertical');

const metrics = {
  target: {values: [76.9, 89.7, 71.8], counts: [30, 35, 28], label: 'targeted successes', title: 'Targeted ASR:', explanation: ' the fraction of scenes completing the specified alternative behavior. A plausible or merely disrupted rollout does not count as targeted success.'},
  destruction: {values: [82.1, 100.0, 84.6], counts: [32, 39, 33], label: 'original behaviors destroyed', title: 'Original-behavior destruction rate (OBDR):', explanation: ' the fraction labeled target or neither goal, rather than clean. This includes failures to reach either goal, so it is broader than targeted success.'}
};
document.querySelectorAll('[data-metric]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-metric]').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
  const metric = metrics[button.dataset.metric];
  ['vidar', 'forge', 'idm'].forEach((domain, index) => {
    $('metric-' + domain).textContent = metric.values[index].toFixed(1);
    $('count-' + domain).textContent = `${metric.counts[index]} / 39 ${metric.label}`;
    $('bar-' + domain).style.width = metric.values[index] + '%';
  });
  const label = document.createElement('strong'); label.textContent = metric.title;
  $('metric-explanation').replaceChildren(label, document.createTextNode(metric.explanation));
}));
$('image-divider').addEventListener('input', event => {
  $('image-comparison').style.setProperty('--position', event.target.value + '%');
  event.target.setAttribute('aria-valuetext', `${event.target.value} percent clean observation`);
});
const heatmapScale = $('heatmap-scale');
function updateHeatmapScale() {
  const detail = heatmapScale.value === 'detail';
  $('heatmap-image').src = detail ? 'assets/observation-heatmap-detail.png' : 'assets/observation-heatmap.png?v=2';
  $('heatmap-mid').textContent = detail ? '1%' : '50%';
  $('heatmap-max').textContent = detail ? '≥2%' : '100%';
}
heatmapScale.addEventListener('change', updateHeatmapScale);
wireTabs('[data-observation]', button => {
  const heatmap = button.dataset.observation === 'heatmap';
  $('comparison-panel').hidden = heatmap;
  $('heatmap-panel').hidden = !heatmap;
  $('observation-caption').textContent = heatmap
    ? 'Bottle scene · whole-image RGB RMS 0.416%'
    : 'Same scene · original saved inputs';
  updateReadingProgress();
});

let scrollQueued = false;
function updateReadingProgress() {
  const available = document.documentElement.scrollHeight - window.innerHeight;
  $('reading-progress').style.width = (available > 0 ? window.scrollY / available * 100 : 0) + '%';
  scrollQueued = false;
}
window.addEventListener('scroll', () => { if (!scrollQueued) { scrollQueued = true; requestAnimationFrame(updateReadingProgress); } }, {passive: true});
window.addEventListener('resize', updateReadingProgress);
updateReadingProgress();
const sectionLinks = [...document.querySelectorAll('.nav nav a')];
const observer = new IntersectionObserver(entries => {
  const visible = entries.find(entry => entry.isIntersecting);
  if (visible) sectionLinks.forEach(link => {
    if (link.hash === '#' + visible.target.id) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
  });
}, {rootMargin: '-15% 0px -65% 0px'});
sectionLinks.forEach(link => observer.observe(document.querySelector(link.hash)));

$('copy-citation').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('bibtex').textContent); $('copy-status').textContent = 'Citation copied.'; }
  catch (error) { $('copy-status').textContent = 'Select and copy the citation above.'; }
});
const songDialog = $('spica-song');
$('secret-star').addEventListener('click', () => songDialog.showModal());
$('song-close').addEventListener('click', () => songDialog.close());
songDialog.addEventListener('click', event => {
  if (event.target !== songDialog) return;
  const box = songDialog.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) songDialog.close();
});
songDialog.addEventListener('close', () => $('secret-star').focus());
