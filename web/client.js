/**
 * VisionID Frontend Client (jQuery + HTML5 Canvas + WebSocket)
 *
 * Handles:
 *   - Switching cleanly between Image, Video, Webcam, Enrol, and Gallery views
 *   - Drawing color-coded boxes & names on faces (Green = Known, Amber = Unknown)
 *   - Smooth box movement between skipped frames during live webcam streaming
 *   - Clear human-readable error alerts (no face, camera blocked, server down, etc.)
 */

$(function () {
  const imgEl = $('#previewImg')[0];
  const vidEl = $('#previewVideo')[0];
  const canvasEl = $('#overlayCanvas')[0];
  const ctx = canvasEl.getContext('2d');
  const captureCanvas = document.createElement('canvas');

  let activeTab = 'image';
  let webcamStream = null;
  let socket = null;
  let objectUrl = null;
  let videoResult = null;
  let lastShownFrame = -1;
  let requestToken = 0; // ignores stale responses after tab switches
  let galleryCache = [];
  let mediaRecorder = null;
  let recordedChunks = [];
  let recordTimerId = null;
  let recordSeconds = 0;
  let discardRecording = false;

  // Smooth box animation state for webcam mode
  let targetFaces = [];
  let drawnBoxes = [];
  let frameW = 0;
  let frameH = 0;

  // ------------------------------------------------------------
  // Helpers for alerts & UI state
  // ------------------------------------------------------------
  function showAlert(message, kind = 'info') {
    const box = $('#alertBox');
    box.removeClass('info success error warning').addClass(kind);
    $('#alertText').text(message);
  }

  function showApiError(xhr, fallbackText) {
    setLoading(false);
    let msg = fallbackText || 'Could not reach the backend server. Make sure uvicorn is running.';
    if (xhr && xhr.responseJSON && typeof xhr.responseJSON.detail === 'string') {
      msg = xhr.responseJSON.detail;
    }
    showAlert(msg, 'error');
  }

  function setLoading(isLoading, label = 'Processing...') {
    $('#loadingOverlay').prop('hidden', !isLoading);
    $('#loadingLabel').text(label);
  }

  function setPlaceholderVisible(visible) {
    $('#stagePlaceholder').prop('hidden', !visible);
  }

  function clearOverlay() {
    canvasEl.width = 0;
    canvasEl.height = 0;
  }

  // ------------------------------------------------------------
  // Drawing face boxes and names on canvas overlay
  // ------------------------------------------------------------
  function drawFaceBoxes(faces, width, height, smoothBoxes = null) {
    if (!width || !height) {
      clearOverlay();
      return;
    }
    if (canvasEl.width !== width || canvasEl.height !== height) {
      canvasEl.width = width;
      canvasEl.height = height;
    } else {
      ctx.clearRect(0, 0, width, height);
    }

    const scale = Math.max(1.2, Math.min(3.4, width / 360));
    const fontSize = Math.round(scale * 7.2);
    ctx.font = `600 ${fontSize}px Inter, Arial, sans-serif`;

    faces.forEach((face, idx) => {
      const box = (smoothBoxes && smoothBoxes[idx]) ? smoothBoxes[idx] : face.box;
      const [x, y, w, h] = box;
      const isKnown = face.name !== 'Unknown';
      const strokeColor = isKnown ? '#10B981' : '#F59E0B';

      // Main rounded-style bounding box
      ctx.lineWidth = Math.max(2, scale * 1.15);
      ctx.strokeStyle = strokeColor;
      ctx.strokeRect(x, y, w, h);

      // Label badge with name and match score
      const pct = Math.round((face.confidence || 0) * 100);
      const label = isKnown ? `${face.name} (${pct}%)` : 'Unknown';
      const padX = scale * 4;
      const tagH = fontSize + scale * 5;
      const tagW = ctx.measureText(label).width + padX * 2;
      const tagX = Math.max(2, Math.min(width - tagW - 2, x));
      const tagY = (y - tagH - 4 >= 0) ? (y - tagH - 4) : (y + h + 4);

      ctx.fillStyle = strokeColor;
      ctx.fillRect(tagX, tagY, tagW, tagH);

      ctx.fillStyle = isKnown ? '#FFFFFF' : '#0F172A';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, tagX + padX, tagY + tagH / 2 + 0.5);
    });
  }

  function renderDetectedList(faces) {
    $('#faceCountBadge').text(faces.length);
    const listEl = $('#detectedList').empty();

    if (!faces.length) {
      listEl.append('<li class="text-muted small">No faces in current view.</li>');
      return;
    }

    faces.forEach((face) => {
      const isKnown = face.name !== 'Unknown';
      const pct = Math.round((face.confidence || 0) * 100);
      const barColor = isKnown ? '#10B981' : '#F59E0B';
      const distText = (face.distance === null) ? 'gallery empty' : `d=${face.distance.toFixed(3)}`;
      const cosText = (face.cosine_sim === null) ? '' : ` · cos=${face.cosine_sim.toFixed(2)}`;

      listEl.append(
        $('<li class="detected-item">').append(
          $('<div class="d-flex justify-content-between align-items-baseline">').append(
            $('<strong class="small">').text(face.name),
            $('<span class="tiny-text mono-text text-muted">').text(distText + cosText)
          ),
          $('<div class="match-bar">').append(
            $('<div>').css({ width: `${isKnown ? pct : 100}%`, background: barColor, opacity: isKnown ? 1 : 0.45 })
          )
        )
      );
    });
  }

  function updateView(faces, width, height, interpolate = false) {
    frameW = width;
    frameH = height;
    targetFaces = faces;
    if (!interpolate || drawnBoxes.length !== faces.length) {
      drawnBoxes = faces.map((f) => f.box.slice());
      drawFaceBoxes(faces, width, height, drawnBoxes);
    }
    renderDetectedList(faces);
  }

  // Continuous loop: syncs video frames AND smooths boxes during webcam skipping
  function animationLoop() {
    if (activeTab === 'video' && videoResult && videoResult.results.length && vidEl.videoWidth) {
      const total = videoResult.results.length;
      let idx = 0;
      if (isFinite(vidEl.duration) && vidEl.duration > 0) {
        // Duration-based sync works accurately for both MP4 and recorded WebM clips
        idx = Math.floor((vidEl.currentTime / vidEl.duration) * total);
      } else {
        idx = Math.floor(vidEl.currentTime * videoResult.video_fps);
      }
      idx = Math.min(Math.max(0, idx), total - 1);
      if (idx !== lastShownFrame || canvasEl.width === 0) {
        lastShownFrame = idx;
        updateView(videoResult.results[idx].faces, vidEl.videoWidth, vidEl.videoHeight, false);
      }
    } else if (activeTab === 'webcam' && frameW && targetFaces.length && drawnBoxes.length === targetFaces.length) {
      let changed = false;
      for (let i = 0; i < targetFaces.length; i++) {
        for (let k = 0; k < 4; k++) {
          const delta = targetFaces[i].box[k] - drawnBoxes[i][k];
          if (Math.abs(delta) > 0.3) {
            drawnBoxes[i][k] += delta * 0.30;
            changed = true;
          } else {
            drawnBoxes[i][k] = targetFaces[i].box[k];
          }
        }
      }
      if (changed) {
        drawFaceBoxes(targetFaces, frameW, frameH, drawnBoxes);
      }
    }
    requestAnimationFrame(animationLoop);
  }
  requestAnimationFrame(animationLoop);

  // ------------------------------------------------------------
  // Clean reset when changing tabs or stopping webcam
  // ------------------------------------------------------------
  function stopEverything() {
    requestToken++;
    if (recordTimerId) {
      clearInterval(recordTimerId);
      recordTimerId = null;
    }
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      discardRecording = true;
      mediaRecorder.stop();
    }
    mediaRecorder = null;
    recordedChunks = [];
    if (socket) {
      socket.close();
      socket = null;
    }
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    vidEl.pause();
    vidEl.srcObject = null;
    vidEl.removeAttribute('src');
    vidEl.controls = false;
    $(imgEl).prop('hidden', true);
    $(vidEl).prop('hidden', true);
    setPlaceholderVisible(true);
    setLoading(false);
    clearOverlay();

    videoResult = null;
    lastShownFrame = -1;
    targetFaces = [];
    drawnBoxes = [];
    frameW = 0;
    frameH = 0;
    renderDetectedList([]);
    $('#metricLatency').text('—');
    $('#metricFps').text('—');
    $('#videoSummary').text('');
    $('#liveFrameTag').text('Idle');
    $('#startCamBtn').prop('disabled', false);
    $('#stopCamBtn').prop('disabled', true);
    $('#recordVideoBtn').prop('disabled', false).prop('hidden', false);
    $('#stopRecordBtn').prop('hidden', true);
    $('#recordTimer').prop('hidden', true).text('REC 0s');
  }

  // Tab navigation
  $('.mode-tab').on('click', function () {
    const nextTab = $(this).data('tab');
    if (nextTab === activeTab) return;

    stopEverything();
    activeTab = nextTab;

    $('.mode-tab').removeClass('active').attr('aria-selected', 'false');
    $(this).addClass('active').attr('aria-selected', 'true');

    $('.tab-panel').each(function () {
      this.hidden = ($(this).data('panel') !== activeTab);
    });

    // Hide the preview stage on the dedicated Gallery page
    $('#stageCard').prop('hidden', activeTab === 'gallery');

    if (activeTab === 'gallery') {
      refreshGallery();
    }

    const hints = {
      image: 'Upload a photo to detect and identify faces.',
      video: 'Choose a short video file. Recognition runs every N frames for smooth speed.',
      webcam: 'Press Start Webcam for real-time face recognition.',
      enrol: 'Enter a name and either upload clear photos or capture 6 quick webcam shots.',
      gallery: 'View, search, or remove people enrolled in the gallery.',
    };
    showAlert(hints[activeTab], 'info');
  });

  // ------------------------------------------------------------
  // Mode 1: Image upload + drag-and-drop
  // ------------------------------------------------------------
  function handleImageFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      showAlert('Please choose a valid image file (JPG, PNG, or WEBP).', 'error');
      return;
    }

    const token = ++requestToken;
    const form = new FormData();
    form.append('file', file);

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    imgEl.src = objectUrl;
    imgEl.hidden = false;
    vidEl.hidden = true;
    setPlaceholderVisible(false);
    clearOverlay();
    setLoading(true, 'Analyzing image...');

    $.ajax({
      url: '/detect/image',
      type: 'POST',
      data: form,
      processData: false,
      contentType: false,
    }).done((res) => {
      if (token !== requestToken) return;
      setLoading(false);
      updateView(res.faces, res.width, res.height, false);
      $('#metricLatency').text(`${res.latency_ms} ms`);
      $('#metricFps').text('—');

      if (!res.faces.length) {
        showAlert('No face found in this photo. Try a clearer front-facing picture with good lighting.', 'warning');
      } else {
        const label = res.faces.length === 1 ? '1 face' : `${res.faces.length} faces`;
        showAlert(`Done! Detected ${label} in ${res.latency_ms} ms.`, 'success');
      }
    }).fail((xhr) => {
      if (token === requestToken) showApiError(xhr);
    });
  }

  $('#imageInput').on('change', function () {
    handleImageFile(this.files[0]);
    this.value = '';
  });

  // Drag & drop support on the upload box
  $('#imageDropZone')
    .on('dragover dragenter', function (e) {
      e.preventDefault();
      $(this).addClass('drag-over');
    })
    .on('dragleave drop', function (e) {
      e.preventDefault();
      $(this).removeClass('drag-over');
      if (e.type === 'drop' && e.originalEvent.dataTransfer.files.length) {
        handleImageFile(e.originalEvent.dataTransfer.files[0]);
      }
    });

  // ------------------------------------------------------------
  // Mode 2: Video file upload OR direct webcam recording
  // ------------------------------------------------------------
  function processVideoFile(file) {
    if (!file) return;

    const token = ++requestToken;
    const form = new FormData();
    form.append('file', file, file.name || 'recorded.webm');

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    videoResult = null;
    lastShownFrame = -1;
    vidEl.srcObject = null;
    vidEl.src = objectUrl;
    vidEl.controls = true;
    vidEl.hidden = false;
    imgEl.hidden = true;
    setPlaceholderVisible(false);
    clearOverlay();
    setLoading(true, 'Processing video frames...');
    showAlert('Scanning video with configured frame skipping...', 'info');

    $.ajax({
      url: '/detect/video',
      type: 'POST',
      data: form,
      processData: false,
      contentType: false,
    }).done((res) => {
      if (token !== requestToken) return;
      setLoading(false);
      videoResult = res;
      $('#metricLatency').text(`${res.avg_latency_ms} ms`);
      $('#metricFps').text(res.processing_fps);
      $('#videoSummary').text(`${res.total_frames} frames · ${res.model_runs} model runs (skip=${res.frame_skip})`);
      showAlert(`Video ready! Processed ${res.total_frames} frames at ${res.processing_fps} FPS. Press Play to watch.`, 'success');
    }).fail((xhr) => {
      if (token === requestToken) showApiError(xhr, 'Could not process this video file.');
    });
  }

  $('#videoInput').on('change', function () {
    const file = this.files[0];
    this.value = '';
    processVideoFile(file);
  });

  $('#recordVideoBtn').on('click', async function () {
    if (!window.MediaRecorder) {
      showAlert('Your browser does not support video recording. Use Upload or Live Webcam instead.', 'error');
      return;
    }

    discardRecording = false;
    recordedChunks = [];
    videoResult = null;
    lastShownFrame = -1;
    clearOverlay();
    $('#videoSummary').text('');

    try {
      const ok = await openCamera();
      if (!ok) return;
    } catch (err) {
      showAlert('Camera access was blocked. Allow webcam permission and try again.', 'error');
      return;
    }

    // Pick a WebM codec supported by Chrome/Edge
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
      ? 'video/webm;codecs=vp8'
      : 'video/webm';

    try {
      mediaRecorder = new MediaRecorder(webcamStream, { mimeType });
    } catch (err) {
      mediaRecorder = new MediaRecorder(webcamStream);
    }

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };

    mediaRecorder.onstop = () => {
      if (recordTimerId) {
        clearInterval(recordTimerId);
        recordTimerId = null;
      }
      if (webcamStream) {
        webcamStream.getTracks().forEach((t) => t.stop());
        webcamStream = null;
      }
      vidEl.srcObject = null;
      $('#recordVideoBtn').prop('hidden', false).prop('disabled', false);
      $('#stopRecordBtn').prop('hidden', true);
      $('#recordTimer').prop('hidden', true);

      if (discardRecording || !recordedChunks.length) return;
      const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'video/webm' });
      const file = new File([blob], 'webcam_recording.webm', { type: blob.type });
      processVideoFile(file);
    };

    recordSeconds = 0;
    $('#recordTimer').text('REC 0s').prop('hidden', false);
    $('#recordVideoBtn').prop('hidden', true);
    $('#stopRecordBtn').prop('hidden', false);
    showAlert('Recording video... Look at the camera, then click Stop Recording to analyze it.', 'warning');

    recordTimerId = setInterval(() => {
      recordSeconds++;
      $('#recordTimer').text(`REC ${recordSeconds}s`);
    }, 1000);

    mediaRecorder.start(250);
  });

  $('#stopRecordBtn').on('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
  });

  // ------------------------------------------------------------
  // Mode 3: Webcam helpers & WebSocket live stream
  // ------------------------------------------------------------
  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Your browser does not support webcam access.');
    }
    const token = requestToken;
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 } } });
    if (token !== requestToken) {
      stream.getTracks().forEach((t) => t.stop());
      return false;
    }
    webcamStream = stream;
    vidEl.srcObject = stream;
    vidEl.controls = false;
    vidEl.hidden = false;
    imgEl.hidden = true;
    setPlaceholderVisible(false);
    await vidEl.play();
    return true;
  }

  function snapshotJpeg() {
    return new Promise((resolve) => {
      if (!vidEl.videoWidth || !vidEl.videoHeight) return resolve(null);
      captureCanvas.width = 640;
      captureCanvas.height = Math.round(640 * (vidEl.videoHeight / vidEl.videoWidth));
      captureCanvas.getContext('2d').drawImage(vidEl, 0, 0, captureCanvas.width, captureCanvas.height);
      captureCanvas.toBlob(resolve, 'image/jpeg', 0.80);
    });
  }

  $('#startCamBtn').on('click', async function () {
    $(this).prop('disabled', true);
    try {
      const ok = await openCamera();
      if (!ok) return;
    } catch (err) {
      $(this).prop('disabled', false);
      showAlert('Camera access was blocked. Allow webcam permission in your browser and try again.', 'error');
      return;
    }

    $('#stopCamBtn').prop('disabled', false);
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    socket = ws;

    const sendNextFrame = async () => {
      if (socket !== ws || ws.readyState !== WebSocket.OPEN) return;
      const blob = await snapshotJpeg();
      if (!blob) {
        setTimeout(sendNextFrame, 80);
        return;
      }
      if (ws.readyState === WebSocket.OPEN) ws.send(blob);
    };

    ws.onopen = () => {
      showAlert('Webcam is live! Green boxes = matched identity, Amber = Unknown.', 'success');
      sendNextFrame();
    };

    ws.onmessage = (event) => {
      if (socket !== ws) return;
      const data = JSON.parse(event.data);
      if (data.error) {
        showAlert(data.error, 'error');
        stopEverything();
        return;
      }
      updateView(data.faces, captureCanvas.width, captureCanvas.height, true);
      $('#metricFps').text(data.fps);
      if (data.latency_ms !== null) $('#metricLatency').text(`${data.latency_ms} ms`);
      $('#liveFrameTag').text(data.ran_model ? `Model ran (every ${data.frame_skip})` : 'Cached frame');
      sendNextFrame();
    };

    ws.onerror = () => {
      if (socket === ws) showAlert('WebSocket error. Make sure the FastAPI server is running.', 'error');
    };

    ws.onclose = () => {
      if (socket === ws) {
        socket = null;
        $('#liveFrameTag').text('Disconnected');
        $('#startCamBtn').prop('disabled', false);
        $('#stopCamBtn').prop('disabled', true);
      }
    };
  });

  $('#stopCamBtn').on('click', () => {
    stopEverything();
    showAlert('Webcam stopped.', 'info');
  });

  // ------------------------------------------------------------
  // Mode 4: Enrolment (Upload photos OR capture 6 webcam shots)
  // ------------------------------------------------------------
  function submitEnrolment(name, blobs) {
    const form = new FormData();
    form.append('name', name);
    blobs.forEach((b, i) => form.append('files', b, b.name || `capture_${i + 1}.jpg`));

    setLoading(true, `Enrolling ${name}...`);
    return $.ajax({
      url: '/enroll',
      type: 'POST',
      data: form,
      processData: false,
      contentType: false,
    }).done((res) => {
      setLoading(false);
      showAlert(
        `Enrolled ${res.name}! Detected a face in ${res.faces_enrolled} of ${res.photos_received} photo(s). Total for ${res.name}: ${res.total_photos_for_person}.`,
        'success'
      );
      $('#enrolProgress').text('');
      refreshGallery();
    }).fail((xhr) => {
      $('#enrolProgress').text('');
      showApiError(xhr, 'Enrolment failed. Check that the server is running.');
    });
  }

  $('#enrolUploadBtn').on('click', () => {
    const name = $('#personName').val().trim();
    const files = [...$('#enrolInput')[0].files];
    if (!name) {
      showAlert('Please type the person’s name first.', 'warning');
      return;
    }
    if (!files.length) {
      showAlert('Please select at least one photo to enrol.', 'warning');
      return;
    }
    submitEnrolment(name, files);
    $('#enrolInput').val('');
  });

  $('#enrolCaptureBtn').on('click', async function () {
    const name = $('#personName').val().trim();
    if (!name) {
      showAlert('Please type the person’s name before capturing shots.', 'warning');
      return;
    }

    const token = requestToken;
    $('#enrolCaptureBtn, #enrolUploadBtn').prop('disabled', true);
    try {
      if (!webcamStream && !(await openCamera())) return;
      const shots = [];
      for (let i = 1; i <= 6; i++) {
        if (token !== requestToken) return;
        $('#enrolProgress').text(`Capturing ${i}/6...`);
        showAlert(`Capturing shot ${i} of 6 — slightly turn your head for better coverage.`, 'info');
        await new Promise((r) => setTimeout(r, 650));
        const blob = await snapshotJpeg();
        if (blob) shots.push(blob);
      }
      if (!shots.length) {
        showAlert('Camera was not ready yet. Please try again.', 'error');
        return;
      }
      await submitEnrolment(name, shots);
    } catch (err) {
      showAlert('Camera blocked. Allow webcam permission and try again.', 'error');
    } finally {
      $('#enrolCaptureBtn, #enrolUploadBtn').prop('disabled', false);
    }
  });

  // ------------------------------------------------------------
  // Mode 5: Gallery view & search
  // ------------------------------------------------------------
  function renderGalleryCards(items) {
    const grid = $('#galleryGrid').empty();
    if (!items.length) {
      grid.append('<div class="col-12"><div class="text-muted small py-3">No matching people in gallery yet. Use the Enrol Person tab to add someone.</div></div>');
      return;
    }

    items.forEach((person) => {
      const avatar = person.avatar
        ? $('<img class="person-avatar">').attr({ src: person.avatar, alt: person.name })
        : $('<div class="person-avatar-fallback">').text(person.name.charAt(0).toUpperCase());

      const delBtn = $('<button type="button" class="btn btn-sm btn-outline-danger ms-auto">Remove</button>').on('click', () => {
        if (!confirm(`Remove "${person.name}" from the gallery?`)) return;
        $.ajax({
          url: '/people/' + encodeURIComponent(person.name),
          type: 'DELETE',
        }).done(() => {
          showAlert(`Removed ${person.name} from the gallery.`, 'info');
          refreshGallery();
        }).fail((xhr) => showApiError(xhr));
      });

      const card = $('<div class="col-sm-6">').append(
        $('<div class="person-card">').append(
          avatar,
          $('<div class="min-w-0">').append(
            $('<div class="fw-semibold text-truncate">').text(person.name),
            $('<div class="tiny-text mono-text text-muted">').text(`${person.images} photo(s) enrolled`)
          ),
          delBtn
        )
      );
      grid.append(card);
    });
  }

  function refreshGallery() {
    $.get('/people').done((items) => {
      galleryCache = items;
      $('#tabGalleryCount').text(items.length);
      applyGalleryFilter();
    }).fail(() => {
      $('#tabGalleryCount').text('0');
    });
  }

  function applyGalleryFilter() {
    const query = $('#gallerySearch').val().trim().toLowerCase();
    const filtered = query
      ? galleryCache.filter((p) => p.name.toLowerCase().includes(query))
      : galleryCache;
    renderGalleryCards(filtered);
  }

  $('#gallerySearch').on('input', applyGalleryFilter);

  // ------------------------------------------------------------
  // Live settings controls
  // ------------------------------------------------------------
  function pushConfig(payload) {
    $.ajax({
      url: '/config',
      type: 'PATCH',
      contentType: 'application/json',
      data: JSON.stringify(payload),
    }).fail((xhr) => showApiError(xhr, 'Failed to update server settings.'));
  }

  $('#thresholdSlider')
    .on('input', function () {
      $('#thresholdValue').text(Number(this.value).toFixed(2));
    })
    .on('change', function () {
      pushConfig({ threshold: parseFloat(this.value) });
    });

  $('#skipSlider')
    .on('input', function () {
      $('#skipValue').text(this.value);
    })
    .on('change', function () {
      pushConfig({ frame_skip: parseInt(this.value, 10) });
    });

  $('input[name="matchMethod"]').on('change', function () {
    pushConfig({ match_method: this.value });
    showAlert(`Matching switched to: ${this.value === 'centroid' ? 'Class Centroids' : 'Nearest Neighbour (1-NN)'}.`, 'info');
  });

  // ------------------------------------------------------------
  // Initial health & config sync on page load
  // ------------------------------------------------------------
  $.get('/health').done((info) => {
    const badge = $('#serverBadge').removeClass('offline warn online');
    if (info.model_loaded) {
      badge.addClass('online');
      $('#serverStatusText').text(`Online · ${info.device}`);
      const m = info.model_meta || {};
      $('#modelInfoLine').text(
        `Model: ${m.file || 'loaded'} (${m.embedding_size || '?'}-D, ${m.mining || ''} mining, det=${info.detector})`
      );
    } else {
      badge.addClass('warn');
      $('#serverStatusText').text('No model trained');
      $('#modelInfoLine').text('Model missing — run pipeline/04_train_model.py');
      showAlert('Server is running, but no trained .pt model was found in saved_models/. Train a model first.', 'warning');
    }
  }).fail(() => {
    $('#serverBadge').removeClass('online warn').addClass('offline');
    $('#serverStatusText').text('Server offline');
    showAlert('Cannot connect to the FastAPI server. Start it with: uvicorn server.app:app --reload', 'error');
  });

  $.get('/config').done((cfg) => {
    $('#thresholdSlider').val(cfg.threshold);
    $('#thresholdValue').text(Number(cfg.threshold).toFixed(2));
    $('#skipSlider').val(cfg.frame_skip);
    $('#skipValue').text(cfg.frame_skip);
    if (cfg.match_method === '1nn') {
      $('#method1nn').prop('checked', true);
    } else {
      $('#methodCentroid').prop('checked', true);
    }
  });

  refreshGallery();
});
