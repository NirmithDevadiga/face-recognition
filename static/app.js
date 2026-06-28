/* ============================================================
   Face Emotion Recognition — Client Application
   ============================================================ */

// ── Configuration ──────────────────────────────────────────
const PREDICT_URL = '/predict';
const CAPTURE_INTERVAL = 500; // ms between frame captures

// ── DOM Elements ───────────────────────────────────────────
const webcam            = document.getElementById('webcam');
const overlay           = document.getElementById('overlay');
const placeholder       = document.getElementById('placeholder');
const startBtn          = document.getElementById('startBtn');
const stopBtn           = document.getElementById('stopBtn');
const statusDot         = document.getElementById('statusDot');
const statusText        = document.getElementById('statusText');
const emotionEmoji      = document.getElementById('emotionEmoji');
const emotionLabel      = document.getElementById('emotionLabel');
const emotionConfidence = document.getElementById('emotionConfidence');
const videoContainer    = document.querySelector('.video-container');

// ── Emotion → Emoji Map ───────────────────────────────────
const EMOTION_EMOJIS = {
  'Angry':    '😠',
  'Disgust':  '🤢',
  'Fear':     '😨',
  'Happy':    '😊',
  'Sad':      '😢',
  'Surprise': '😲',
  'Neutral':  '😐'
};

// ── State ──────────────────────────────────────────────────
let stream          = null;
let captureInterval = null;
let isProcessing    = false;

// ============================================================
//  START CAMERA
// ============================================================
startBtn.addEventListener('click', async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });

    webcam.srcObject = stream;

    webcam.onloadedmetadata = () => {
      overlay.width  = webcam.videoWidth;
      overlay.height = webcam.videoHeight;
    };

    placeholder.style.display = 'none';
    webcam.style.display      = 'block';
    overlay.style.display     = 'block';
    startBtn.disabled         = true;
    stopBtn.disabled          = false;

    // Activate scanline effect
    videoContainer.classList.add('scanning');

    setStatus('connected', 'Camera active — detecting faces…');
    captureInterval = setInterval(captureAndPredict, CAPTURE_INTERVAL);
  } catch (err) {
    setStatus('error', 'Camera access denied: ' + err.message);
  }
});

// ============================================================
//  STOP CAMERA
// ============================================================
stopBtn.addEventListener('click', () => {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }

  clearInterval(captureInterval);
  captureInterval = null;

  webcam.style.display      = 'none';
  overlay.style.display     = 'none';
  placeholder.style.display = 'flex';
  startBtn.disabled         = false;
  stopBtn.disabled          = true;

  videoContainer.classList.remove('scanning');

  clearOverlay();
  resetEmotionDisplay();
  setStatus('idle', 'Camera stopped');
});

// ============================================================
//  CAPTURE FRAME & PREDICT
// ============================================================
async function captureAndPredict() {
  if (isProcessing || !stream) return;
  isProcessing = true;

  try {
    // Off-screen canvas to grab the current video frame
    const captureCanvas  = document.createElement('canvas');
    captureCanvas.width  = webcam.videoWidth;
    captureCanvas.height = webcam.videoHeight;
    const ctx = captureCanvas.getContext('2d');
    ctx.drawImage(webcam, 0, 0);

    // JPEG → base64 (strip the data-URL prefix)
    const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.8);
    const base64  = dataUrl.split(',')[1];

    // POST to backend
    const response = await fetch(PREDICT_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64 })
    });

    if (!response.ok) throw new Error('Server error ' + response.status);

    const result = await response.json();

    if (result.emotion) {
      setStatus('detecting', `Detected: ${result.emotion}`);
      updateEmotionDisplay(result.emotion, result.confidence, result.all_scores);
      drawFaceBox(result.face_box);
    } else {
      setStatus('connected', result.message || 'No face detected');
      clearOverlay();
      // Keep last bars visible (don't reset instantly)
    }
  } catch (err) {
    console.error('[captureAndPredict]', err);
    setStatus('error', 'Connection error — retrying…');
  } finally {
    isProcessing = false;
  }
}

// ============================================================
//  DRAW FACE BOUNDING BOX
// ============================================================
function drawFaceBox(box) {
  if (!box) { clearOverlay(); return; }

  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const [x, y, w, h] = box;
  const cornerLen = Math.min(w, h) * 0.2;

  // ── Glowing corner markers ──
  ctx.strokeStyle = '#00f5ff';
  ctx.lineWidth   = 2.5;
  ctx.shadowColor = '#00f5ff';
  ctx.shadowBlur  = 15;
  ctx.lineCap     = 'round';

  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + cornerLen);
  ctx.lineTo(x, y);
  ctx.lineTo(x + cornerLen, y);
  // Top-right
  ctx.moveTo(x + w - cornerLen, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + cornerLen);
  // Bottom-right
  ctx.moveTo(x + w, y + h - cornerLen);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - cornerLen, y + h);
  // Bottom-left
  ctx.moveTo(x + cornerLen, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - cornerLen);
  ctx.stroke();

  // ── Subtle full rectangle ──
  ctx.shadowBlur   = 0;
  ctx.strokeStyle  = 'rgba(0, 245, 255, 0.3)';
  ctx.lineWidth    = 1;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash([]);
}

function clearOverlay() {
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

// ============================================================
//  UPDATE EMOTION DISPLAY & BARS
// ============================================================
function updateEmotionDisplay(emotion, confidence, allScores) {
  // Hero section
  emotionEmoji.textContent      = EMOTION_EMOJIS[emotion] || '🎭';
  emotionLabel.textContent      = emotion;
  emotionConfidence.textContent = (confidence * 100).toFixed(1) + '%';

  // Pulse the hero card
  const currentEmotionEl = document.getElementById('currentEmotion');
  currentEmotionEl.classList.add('active');

  // Update individual bars
  if (allScores) {
    for (const [emo, score] of Object.entries(allScores)) {
      const fill  = document.getElementById(`bar-fill-${emo}`);
      const value = document.getElementById(`bar-value-${emo}`);

      if (fill)  fill.style.width    = (score * 100).toFixed(1) + '%';
      if (value) value.textContent   = (score * 100).toFixed(1) + '%';

      // Highlight dominant bar
      const barItem = fill?.closest('.emotion-bar-item');
      if (barItem) {
        barItem.classList.toggle('dominant', emo === emotion);
      }
    }
  }
}

function resetEmotionDisplay() {
  emotionEmoji.textContent      = '🎭';
  emotionLabel.textContent      = '—';
  emotionConfidence.textContent = '';

  const currentEmotionEl = document.getElementById('currentEmotion');
  currentEmotionEl.classList.remove('active');

  const emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
  emotions.forEach(emo => {
    const fill  = document.getElementById(`bar-fill-${emo}`);
    const value = document.getElementById(`bar-value-${emo}`);
    if (fill)  fill.style.width  = '0%';
    if (value) value.textContent = '0%';

    const barItem = fill?.closest('.emotion-bar-item');
    if (barItem) barItem.classList.remove('dominant');
  });
}

// ============================================================
//  STATUS INDICATOR
// ============================================================
function setStatus(state, text) {
  statusDot.className    = 'status-dot status-' + state;
  statusText.textContent = text;
}
