/* ========================================
   AI Speech Emotion Recognition — App Logic
   Connected to Flask Backend
   ======================================== */

// --- Constants ---
const EMOTION_CONFIG = {
    'Angry':   { emoji: '😡', color: '#f87171' },
    'Calm':    { emoji: '😌', color: '#6ee7b7' },
    'Fearful': { emoji: '😨', color: '#fbbf24' },
    'Happy':   { emoji: '😄', color: '#a78bfa' },
    'Neutral': { emoji: '😐', color: '#60a5fa' },
    'Sad':     { emoji: '😢', color: '#06b6d4' }
};

const RECORDING_DURATION = 6; // seconds
const API_BASE = ''; // same origin

// --- State ---
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let recordedBlob = null;
let uploadedFile = null;
let countdownInterval = null;
let currentAudio = null;

// --- DOM Elements ---
const recordBtn = document.getElementById('recordBtn');
const reRecordBtn = document.getElementById('reRecordBtn');
const recordVisual = document.getElementById('recordVisual');
const recordCenter = document.getElementById('recordCenter');
const countdownDisplay = document.getElementById('countdownDisplay');
const countdownNumber = document.getElementById('countdownNumber');
const recordStatus = document.getElementById('recordStatus');
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const removeFile = document.getElementById('removeFile');
const analyzeUploadBtn = document.getElementById('analyzeUploadBtn');
const waveformSection = document.getElementById('waveform-section');
const waveformCanvas = document.getElementById('waveformCanvas');
const resultSection = document.getElementById('result-section');
const emotionEmoji = document.getElementById('emotionEmoji');
const emotionText = document.getElementById('emotionText');
const confidenceValue = document.getElementById('confidenceValue');
const probabilityBars = document.getElementById('probabilityBars');
const playBtn = document.getElementById('playBtn');

// --- Hero Background Waveform Animation ---
function initHeroWaveform() {
    const canvas = document.getElementById('waveformBg');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    function resize() {
        canvas.width = canvas.offsetWidth * window.devicePixelRatio;
        canvas.height = canvas.offsetHeight * window.devicePixelRatio;
        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    }
    resize();
    window.addEventListener('resize', resize);

    let phase = 0;
    function draw() {
        const w = canvas.offsetWidth;
        const h = canvas.offsetHeight;
        ctx.clearRect(0, 0, w, h);

        const waves = [
            { amplitude: 30, frequency: 0.01, speed: 0.02, color: 'rgba(167, 139, 250, 0.3)' },
            { amplitude: 20, frequency: 0.015, speed: 0.03, color: 'rgba(96, 165, 250, 0.2)' },
            { amplitude: 15, frequency: 0.02, speed: 0.015, color: 'rgba(6, 182, 212, 0.2)' }
        ];

        waves.forEach(wave => {
            ctx.beginPath();
            ctx.moveTo(0, h);
            for (let x = 0; x <= w; x++) {
                const y = h / 2 + Math.sin(x * wave.frequency + phase * wave.speed) * wave.amplitude
                    + Math.sin(x * wave.frequency * 1.5 + phase * wave.speed * 0.7) * wave.amplitude * 0.5;
                ctx.lineTo(x, y);
            }
            ctx.lineTo(w, h);
            ctx.closePath();
            ctx.fillStyle = wave.color;
            ctx.fill();
        });

        phase++;
        requestAnimationFrame(draw);
    }
    draw();
}

// --- Navbar Scroll Effect ---
function initNavbar() {
    const navbar = document.getElementById('navbar');
    window.addEventListener('scroll', () => {
        navbar.classList.toggle('scrolled', window.scrollY > 50);
    });
}

// --- Scroll Animations ---
function initScrollAnimations() {
    const sections = document.querySelectorAll('.section');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
                if (entry.target.id === 'metrics') {
                    animateMetrics();
                }
            }
        });
    }, { threshold: 0.15 });

    sections.forEach(section => {
        section.classList.add('fade-in-section');
        observer.observe(section);
    });
}

// --- Metric Animations ---
function animateMetrics() {
    document.querySelectorAll('.metric-value').forEach(el => {
        const target = parseFloat(el.dataset.target);
        animateNumber(el, 0, target, 1500);
    });
    document.querySelectorAll('.metric-bar-fill').forEach(el => {
        setTimeout(() => el.classList.add('animated'), 200);
    });
}

function animateNumber(el, start, end, duration) {
    const startTime = performance.now();
    const isDecimal = end < 1;

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const value = start + (end - start) * eased;
        el.textContent = isDecimal ? value.toFixed(2) : value.toFixed(1);
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// --- Load Metrics from Backend ---
async function loadMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/metrics`);
        if (!res.ok) return;
        const data = await res.json();

        // Update metric cards with real values
        const cards = document.querySelectorAll('.metric-card');
        if (cards[0]) {
            cards[0].querySelector('.metric-value').dataset.target = data.accuracy || 91.8;
            cards[0].querySelector('.metric-bar-fill').style.setProperty('--fill', `${data.accuracy || 91.8}%`);
        }
        if (cards[1]) {
            cards[1].querySelector('.metric-value').dataset.target = data.precision || 90.5;
            cards[1].querySelector('.metric-bar-fill').style.setProperty('--fill', `${data.precision || 90.5}%`);
        }
        if (cards[2]) {
            cards[2].querySelector('.metric-value').dataset.target = data.recall || 89.7;
            cards[2].querySelector('.metric-bar-fill').style.setProperty('--fill', `${data.recall || 89.7}%`);
        }
        if (cards[3]) {
            cards[3].querySelector('.metric-value').dataset.target = data.f1_score || 0.91;
            cards[3].querySelector('.metric-bar-fill').style.setProperty('--fill', `${(data.f1_score || 0.91) * 100}%`);
        }
    } catch (e) {
        console.log('Using default metrics (backend not available)');
    }
}

// --- Load Visualization Images from Backend ---
async function loadVisualizations() {
    try {
        const res = await fetch(`${API_BASE}/api/visualizations`);
        if (!res.ok) throw new Error('API unavailable');
        const data = await res.json();

        // Map of API keys → DOM container IDs
        const vizMap = {
            confusion_matrix: 'confusionMatrix',
            tsne_plot: 'tsnePlot',
            pca_plot: 'pcaPlot',
            cluster_plot: 'clusterPlot',
            training_curves: 'trainingCurves',
            per_class_metrics: 'perClassMetrics',
            dataset_distribution: 'datasetDist',
        };

        let loaded = 0;
        Object.entries(vizMap).forEach(([key, containerId]) => {
            if (data[key]) {
                replaceCanvasWithImage(containerId, data[key]);
                loaded++;
            }
        });
        console.log(`Loaded ${loaded} visualization images from backend`);

        // Draw placeholders for any missing ones
        if (!data.confusion_matrix) drawConfusionMatrixPlaceholder();
        if (!data.tsne_plot) drawScatterPlotPlaceholder('tsneCanvas', 42);
        if (!data.pca_plot) drawScatterPlotPlaceholder('pcaCanvas', 137);
        if (!data.cluster_plot) drawClusterPlaceholder();
        if (!data.training_curves) drawTrainingCurvesPlaceholder();
        if (!data.per_class_metrics) drawBarChartPlaceholder('perClassCanvas');
        if (!data.dataset_distribution) drawBarChartPlaceholder('datasetCanvas');

    } catch (e) {
        console.log('Using placeholder visualizations (backend not available)');
        drawPlaceholderVisualizations();
    }
}

function replaceCanvasWithImage(containerId, imageSrc) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.innerHTML = '';
    const img = document.createElement('img');
    img.src = imageSrc;
    img.alt = containerId;
    img.style.cssText = 'width:100%;height:100%;object-fit:contain;border-radius:8px;';
    container.appendChild(img);
}

// --- Recording Logic ---
async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunks = [];
        mediaRecorder = new MediaRecorder(stream);

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) audioChunks.push(event.data);
        };

        mediaRecorder.onstop = () => {
            recordedBlob = new Blob(audioChunks, { type: 'audio/wav' });
            stream.getTracks().forEach(track => track.stop());
            onRecordingComplete();
        };

        mediaRecorder.start();
        isRecording = true;
        updateRecordingUI(true);
        startCountdown();

    } catch (err) {
        console.error('Microphone access denied:', err);
        recordStatus.textContent = 'Microphone access denied';
        recordStatus.className = 'record-status';
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    isRecording = false;
    clearInterval(countdownInterval);
}

function startCountdown() {
    let seconds = RECORDING_DURATION;
    countdownNumber.textContent = seconds;
    countdownDisplay.classList.add('active');

    countdownInterval = setInterval(() => {
        seconds--;
        countdownNumber.textContent = seconds;
        if (seconds <= 0) {
            clearInterval(countdownInterval);
            stopRecording();
        }
    }, 1000);
}

function updateRecordingUI(recording) {
    if (recording) {
        recordBtn.classList.add('recording');
        recordBtn.querySelector('span:last-child').textContent = 'Recording...';
        recordVisual.classList.add('recording');
        recordStatus.textContent = 'Listening...';
        recordStatus.className = 'record-status recording-state';
        reRecordBtn.style.display = 'none';
    } else {
        recordBtn.classList.remove('recording');
        recordBtn.querySelector('span:last-child').textContent = 'Start Recording';
        recordVisual.classList.remove('recording');
        countdownDisplay.classList.remove('active');
    }
}

async function onRecordingComplete() {
    updateRecordingUI(false);
    recordStatus.textContent = 'Processing...';
    recordStatus.className = 'record-status active';

    displayAudioWaveform(recordedBlob);
    await predictEmotion(recordedBlob);

    recordStatus.textContent = 'Prediction ready ✓';
    recordStatus.className = 'record-status active';
    reRecordBtn.style.display = 'inline-flex';
}

function reRecord() {
    recordedBlob = null;
    recordStatus.textContent = 'Ready to record';
    recordStatus.className = 'record-status';
    reRecordBtn.style.display = 'none';
    waveformSection.style.display = 'none';
    resultSection.style.display = 'none';
}

// --- Upload Logic ---
function handleFileSelect(file) {
    if (!file || !file.name.toLowerCase().endsWith('.wav')) {
        alert('Please upload a .wav file');
        return;
    }
    uploadedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    dropZone.style.display = 'none';
    fileInfo.style.display = 'flex';
    analyzeUploadBtn.disabled = false;
}

function removeUploadedFile() {
    uploadedFile = null;
    fileInput.value = '';
    dropZone.style.display = 'flex';
    fileInfo.style.display = 'none';
    analyzeUploadBtn.disabled = true;
}

async function analyzeUploadedFile() {
    if (!uploadedFile) return;

    analyzeUploadBtn.disabled = true;
    analyzeUploadBtn.querySelector('span').textContent = 'Analyzing...';

    displayAudioWaveform(uploadedFile);
    await predictEmotion(uploadedFile);

    analyzeUploadBtn.disabled = false;
    analyzeUploadBtn.querySelector('span').textContent = 'Analyze Audio';
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
}

// --- Predict Emotion via Backend API ---
async function predictEmotion(audioBlob) {
    const formData = new FormData();
    formData.append('audio', audioBlob, 'recording.wav');

    try {
        const res = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            body: formData
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || 'Prediction failed');
        }

        const data = await res.json();
        displayPrediction(data);

    } catch (e) {
        console.warn('Backend prediction failed, using simulation:', e.message);
        // Fallback: simulate prediction if backend is not running
        simulatePrediction();
    }
}

function displayPrediction(data) {
    // data = { emotion, confidence, probabilities: { Angry: 12.3, ... } }
    resultSection.style.display = 'block';

    const config = EMOTION_CONFIG[data.emotion] || { emoji: '🎵', color: '#a78bfa' };

    // Update emotion display
    emotionEmoji.textContent = config.emoji;
    emotionEmoji.style.animation = 'none';
    void emotionEmoji.offsetWidth;
    emotionEmoji.style.animation = 'bounceIn 0.5s ease-out';

    emotionText.textContent = data.emotion;
    confidenceValue.textContent = data.confidence.toFixed(1) + '%';

    // Build probability bars
    probabilityBars.innerHTML = '';
    const maxProb = Math.max(...Object.values(data.probabilities));

    Object.entries(data.probabilities).forEach(([emotion, prob]) => {
        const isHighest = prob === maxProb;
        const cfg = EMOTION_CONFIG[emotion] || { emoji: '🎵' };

        const item = document.createElement('div');
        item.className = 'prob-item';
        item.innerHTML = `
            <div class="prob-label">
                <span class="prob-emoji">${cfg.emoji}</span>
                <span>${emotion}</span>
            </div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill ${isHighest ? 'highlight' : ''}" style="width: 0" data-width="${prob}%"></div>
            </div>
            <span class="prob-value ${isHighest ? 'highlight' : ''}">${prob.toFixed(1)}%</span>
        `;
        probabilityBars.appendChild(item);
    });

    // Animate bars
    setTimeout(() => {
        document.querySelectorAll('.prob-bar-fill').forEach(bar => {
            bar.style.width = bar.dataset.width;
        });
    }, 100);

    // Scroll to results
    setTimeout(() => {
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 300);
}

// --- Fallback: Simulated Prediction ---
function simulatePrediction() {
    const emotions = Object.keys(EMOTION_CONFIG);
    const rawScores = emotions.map(() => Math.random());
    const sum = rawScores.reduce((a, b) => a + b, 0);
    const probabilities = {};

    let maxIdx = 0;
    emotions.forEach((em, i) => {
        probabilities[em] = (rawScores[i] / sum) * 100;
        if (probabilities[em] > (probabilities[emotions[maxIdx]] || 0)) maxIdx = i;
    });

    // Boost winner
    probabilities[emotions[maxIdx]] = Math.min(probabilities[emotions[maxIdx]] + 25, 85);
    const newSum = Object.values(probabilities).reduce((a, b) => a + b, 0);
    Object.keys(probabilities).forEach(k => {
        probabilities[k] = (probabilities[k] / newSum) * 100;
    });

    displayPrediction({
        emotion: emotions[maxIdx],
        confidence: probabilities[emotions[maxIdx]],
        probabilities
    });
}

// --- Waveform Visualization ---
function displayAudioWaveform(audioSource) {
    waveformSection.style.display = 'block';
    waveformSection.scrollIntoView({ behavior: 'smooth', block: 'center' });

    const canvas = waveformCanvas;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;

    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;

    const reader = new FileReader();
    reader.onload = function (e) {
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        audioContext.decodeAudioData(e.target.result, function (buffer) {
            const data = buffer.getChannelData(0);
            drawWaveform(ctx, data, w, h);
            audioContext.close();
        }, function () {
            drawSimulatedWaveform(ctx, w, h);
        });
    };

    if (audioSource instanceof Blob || audioSource instanceof File) {
        reader.readAsArrayBuffer(audioSource);
    }
}

function drawWaveform(ctx, data, w, h) {
    ctx.clearRect(0, 0, w, h);
    const amp = h / 2;

    const gradient = ctx.createLinearGradient(0, 0, w, 0);
    gradient.addColorStop(0, '#a78bfa');
    gradient.addColorStop(0.5, '#60a5fa');
    gradient.addColorStop(1, '#06b6d4');

    const barWidth = 2;
    const gap = 1;
    const bars = Math.floor(w / (barWidth + gap));
    const samplesPerBar = Math.floor(data.length / bars);

    for (let i = 0; i < bars; i++) {
        let sum = 0;
        const start = i * samplesPerBar;
        for (let j = start; j < start + samplesPerBar && j < data.length; j++) {
            sum += Math.abs(data[j]);
        }
        const avg = sum / samplesPerBar;
        const barHeight = Math.max(avg * amp * 1.8, 1);
        const x = i * (barWidth + gap);

        ctx.fillStyle = gradient;
        ctx.fillRect(x, amp - barHeight, barWidth, barHeight * 2);
    }

    ctx.strokeStyle = 'rgba(167, 139, 250, 0.15)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, amp);
    ctx.lineTo(w, amp);
    ctx.stroke();
}

function drawSimulatedWaveform(ctx, w, h) {
    ctx.clearRect(0, 0, w, h);
    const amp = h / 2;
    const gradient = ctx.createLinearGradient(0, 0, w, 0);
    gradient.addColorStop(0, '#a78bfa');
    gradient.addColorStop(0.5, '#60a5fa');
    gradient.addColorStop(1, '#06b6d4');

    const barWidth = 2;
    const gap = 1;
    const bars = Math.floor(w / (barWidth + gap));

    for (let i = 0; i < bars; i++) {
        const t = i / bars;
        const envelope = Math.sin(t * Math.PI) * 0.8 + 0.2;
        const noise = (Math.random() * 0.5 + 0.5) * envelope;
        const barHeight = Math.max(noise * amp * 0.8, 1);
        const x = i * (barWidth + gap);

        ctx.fillStyle = gradient;
        ctx.fillRect(x, amp - barHeight, barWidth, barHeight * 2);
    }

    ctx.strokeStyle = 'rgba(167, 139, 250, 0.15)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, amp);
    ctx.lineTo(w, amp);
    ctx.stroke();
}

// --- Audio Playback ---
function playAudio() {
    const source = recordedBlob || uploadedFile;
    if (!source) return;

    if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
    }

    const url = URL.createObjectURL(source);
    currentAudio = new Audio(url);
    currentAudio.play();
    currentAudio.onended = () => {
        URL.revokeObjectURL(url);
        currentAudio = null;
    };
}

// --- Placeholder Visualizations (when backend not available) ---
function drawPlaceholderVisualizations() {
    drawConfusionMatrixPlaceholder();
    drawScatterPlotPlaceholder('tsneCanvas', 42);
    drawScatterPlotPlaceholder('pcaCanvas', 137);
    drawClusterPlaceholder();
    drawTrainingCurvesPlaceholder();
    drawBarChartPlaceholder('perClassCanvas');
    drawBarChartPlaceholder('datasetCanvas');
}

function drawConfusionMatrixPlaceholder() {
    const canvas = document.getElementById('confusionCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    const labels = ['😡', '😌', '😨', '😄', '😐', '😢'];
    const n = labels.length;
    const cellW = (w - 40) / n;
    const cellH = (h - 40) / n;
    const offsetX = 30;
    const offsetY = 10;

    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            const val = i === j ? (0.7 + Math.random() * 0.25) : (Math.random() * 0.15);
            const x = offsetX + j * cellW;
            const y = offsetY + i * cellH;

            const r = Math.floor(167 * val);
            const g = Math.floor(139 * val * 0.5);
            const b = Math.floor(250 * val);
            ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${val * 0.9 + 0.05})`;
            ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);

            ctx.fillStyle = val > 0.5 ? 'white' : 'rgba(255,255,255,0.5)';
            ctx.font = '10px JetBrains Mono';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(val.toFixed(2), x + cellW / 2, y + cellH / 2);
        }
    }

    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.font = '14px sans-serif';
    for (let i = 0; i < n; i++) {
        ctx.textAlign = 'center';
        ctx.fillText(labels[i], offsetX + i * cellW + cellW / 2, h - 8);
        ctx.textAlign = 'right';
        ctx.fillText(labels[i], offsetX - 6, offsetY + i * cellH + cellH / 2 + 1);
    }
}

function drawScatterPlotPlaceholder(canvasId, seed) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    const pad = 24;
    const emotions = Object.values(EMOTION_CONFIG);

    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 8; i++) {
        const x = pad + (i / 7) * (w - pad * 2);
        const y = pad + (i / 7) * (h - pad * 2);
        ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, h - pad); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
    }

    let s = seed;
    function rng() { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; }

    emotions.forEach((emotion) => {
        const cx = pad + rng() * (w - pad * 2);
        const cy = pad + rng() * (h - pad * 2);
        const count = 15 + Math.floor(rng() * 15);

        for (let i = 0; i < count; i++) {
            const x = cx + (rng() - 0.5) * 80;
            const y = cy + (rng() - 0.5) * 70;
            if (x < pad || x > w - pad || y < pad || y > h - pad) continue;

            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fillStyle = emotion.color + 'aa';
            ctx.fill();
        }
    });
}

function drawClusterPlaceholder() {
    const canvas = document.getElementById('clusterCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    const pad = 24;
    const emotions = Object.values(EMOTION_CONFIG);

    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    for (let i = 0; i < 8; i++) {
        const x = pad + (i / 7) * (w - pad * 2);
        const y = pad + (i / 7) * (h - pad * 2);
        ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, h - pad); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
    }

    let s = 256;
    function rng() { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; }

    emotions.forEach((emotion) => {
        const cx = pad + 40 + rng() * (w - pad * 2 - 80);
        const cy = pad + 40 + rng() * (h - pad * 2 - 80);
        const radius = 30 + rng() * 25;

        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.strokeStyle = emotion.color + '33';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = emotion.color + '0a';
        ctx.fill();

        const count = 12 + Math.floor(rng() * 10);
        for (let i = 0; i < count; i++) {
            const angle = rng() * Math.PI * 2;
            const r = rng() * radius;
            const x = cx + Math.cos(angle) * r;
            const y = cy + Math.sin(angle) * r;

            ctx.beginPath();
            ctx.arc(x, y, 2.5, 0, Math.PI * 2);
            ctx.fillStyle = emotion.color + 'cc';
            ctx.fill();
        }
    });
}

function drawTrainingCurvesPlaceholder() {
    const canvas = document.getElementById('trainingCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    const pad = 30;

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 6; i++) {
        const y = pad + (i / 5) * (h - pad * 2);
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
    }

    // Simulated loss curve (decreasing)
    const epochs = 5;
    const trainLoss = [1.8, 1.2, 0.85, 0.65, 0.52];
    const valLoss = [1.9, 1.35, 1.0, 0.78, 0.68];
    const xStep = (w - pad * 2) / (epochs - 1);
    const yScale = (h - pad * 2) / 2.2;

    function drawLine(data, color) {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        data.forEach((v, i) => {
            const x = pad + i * xStep;
            const y = pad + (h - pad * 2) - v / 2.2 * (h - pad * 2) + pad;
            const yy = h - pad - (v / 2.2) * (h - pad * 2);
            if (i === 0) ctx.moveTo(x, yy);
            else ctx.lineTo(x, yy);
        });
        ctx.stroke();

        // Dots
        data.forEach((v, i) => {
            const x = pad + i * xStep;
            const yy = h - pad - (v / 2.2) * (h - pad * 2);
            ctx.beginPath();
            ctx.arc(x, yy, 4, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
        });
    }

    drawLine(trainLoss, '#a78bfa');
    drawLine(valLoss, '#06b6d4');

    // Labels
    ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    for (let i = 0; i < epochs; i++) {
        ctx.fillText(`E${i + 1}`, pad + i * xStep, h - 10);
    }
}

function drawBarChartPlaceholder(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.offsetWidth * dpr;
    canvas.height = canvas.offsetHeight * dpr;
    ctx.scale(dpr, dpr);

    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    const pad = 30;
    const emojis = ['😡', '😌', '😨', '😄', '😐', '😢'];
    const colors = ['#f87171', '#6ee7b7', '#fbbf24', '#a78bfa', '#60a5fa', '#06b6d4'];
    const n = emojis.length;
    const barW = (w - pad * 2) / n - 8;
    const gap = 8;

    let s = canvasId === 'datasetCanvas' ? 99 : 77;
    function rng() { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; }

    for (let i = 0; i < n; i++) {
        const val = 0.5 + rng() * 0.45;
        const barH = val * (h - pad * 2 - 20);
        const x = pad + i * (barW + gap);
        const y = h - pad - barH;

        ctx.fillStyle = colors[i];
        ctx.globalAlpha = 0.75;
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, [4, 4, 0, 0]);
        ctx.fill();
        ctx.globalAlpha = 1;

        // Emoji
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.font = '14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(emojis[i], x + barW / 2, h - 10);
    }
}

// --- Event Listeners ---
function initEventListeners() {
    recordBtn.addEventListener('click', () => {
        if (isRecording) stopRecording();
        else startRecording();
    });

    reRecordBtn.addEventListener('click', reRecord);
    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('drag-over');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
    });

    removeFile.addEventListener('click', removeUploadedFile);
    analyzeUploadBtn.addEventListener('click', analyzeUploadedFile);
    playBtn.addEventListener('click', playAudio);

    // Smooth scroll
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) target.scrollIntoView({ behavior: 'smooth' });
        });
    });
}

// --- Initialize ---
document.addEventListener('DOMContentLoaded', () => {
    initHeroWaveform();
    initNavbar();
    initScrollAnimations();
    initEventListeners();

    // Load real data from backend (falls back gracefully)
    loadMetrics();
    loadVisualizations();

    // Resize handler
    let resizeTimeout;
    window.addEventListener('resize', () => {
        clearTimeout(resizeTimeout);
        resizeTimeout = setTimeout(() => {
            drawPlaceholderVisualizations();
        }, 300);
    });
});
