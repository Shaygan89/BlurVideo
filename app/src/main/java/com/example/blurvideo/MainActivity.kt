package com.example.blurvideo

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.RectF
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Rational
import android.util.Size
import android.view.MotionEvent
import android.view.Surface
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraEffect
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.ViewPort
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.example.blurvideo.ui.theme.BlurVideoTheme
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            BlurVideoTheme {
                BlurVideoScreen(lifecycleOwner = this@MainActivity)
            }
        }
    }
}

@Composable
private fun BlurVideoScreen(lifecycleOwner: LifecycleOwner) {
    val context = LocalContext.current
    var blurEnabled by remember { mutableStateOf(false) }
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var videoCapture by remember { mutableStateOf<VideoCapture<Recorder>?>(null) }
    var recordingRequested by remember { mutableStateOf(false) }
    var requestedAudio by remember { mutableStateOf(false) }
    var activeRecording by remember { mutableStateOf(false) }
    var recordingStatus by remember { mutableStateOf("Ready to record") }
    var trackingStatus by remember { mutableStateOf("Off") }
    var segmentationEngineStatus by remember { mutableStateOf("Off") }
    var depthEngineStatus by remember { mutableStateOf("Off") }
    var cameraStatus by remember { mutableStateOf("Starting camera…") }
    var focusStatus by remember { mutableStateOf("Tap the preview to focus") }
    var focusMarker by remember { mutableStateOf<Offset?>(null) }
    var trackedBox by remember { mutableStateOf<TrackedObjectBox?>(null) }
    var processedFrames by remember { mutableIntStateOf(0) }
    var recordingDuration by remember { mutableStateOf("00:00") }

    // Compatible mode lets Compose draw the focus indicator above PreviewView.
    val previewView = remember(context) {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val objectDetectorExecutor = remember { Executors.newSingleThreadExecutor() }
    val recordingReference = remember { AtomicReference<Recording?>(null) }

    fun beginRecording(withAudio: Boolean) {
        val capture = videoCapture
        if (capture == null || recordingReference.get() != null) {
            recordingStatus = "Camera is not ready to record"
            return
        }

        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val fileName = "BlurVideo_$stamp.mp4"
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/BlurVideo")
            }
        }
        val output = MediaStoreOutputOptions.Builder(
            context.contentResolver,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        ).setContentValues(values).build()

        try {
            activeRecording = true
            recordingStatus = if (withAudio) {
                "Preparing recording…"
            } else {
                "Preparing silent recording…"
            }
            var pending = capture.output.prepareRecording(context, output)
            if (withAudio) pending = pending.withAudioEnabled()

            val recording = pending.start(ContextCompat.getMainExecutor(context)) { event ->
                when (event) {
                    is VideoRecordEvent.Start -> {
                        activeRecording = true
                        recordingStatus = if (blurEnabled) {
                            "Recording blurred video"
                        } else {
                            "Recording video"
                        }
                    }
                    is VideoRecordEvent.Status -> {
                        val seconds = event.recordingStats.recordedDurationNanos / 1_000_000_000L
                        recordingDuration = "%02d:%02d".format(seconds / 60, seconds % 60)
                    }
                    is VideoRecordEvent.Finalize -> {
                        activeRecording = false
                        recordingReference.set(null)
                        recordingStatus = if (!event.hasError()) {
                            "Saved to Movies/BlurVideo"
                        } else {
                            "Recording failed (${event.error})"
                        }
                        recordingRequested = false
                    }
                }
            }
            recordingReference.set(recording)
            recordingStatus = "Preparing recording…"
        } catch (error: Exception) {
            activeRecording = false
            recordingStatus = "Could not start recording: ${error.message ?: "unknown error"}"
            recordingRequested = false
        }
    }

    LaunchedEffect(recordingRequested, videoCapture) {
        if (recordingRequested && videoCapture != null &&
            recordingReference.get() == null
        ) {
            beginRecording(withAudio = requestedAudio)
        }
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        cameraStatus = if (granted) "Starting camera…" else "Camera permission denied"
    }

    // Microphone is optional; denying it still permits silent video recording.
    val audioPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        requestedAudio = granted
        if (!granted) recordingStatus = "Microphone unavailable; recording without audio"
        recordingRequested = true
    }

    DisposableEffect(analysisExecutor, objectDetectorExecutor) {
        onDispose {
            analysisExecutor.shutdown()
            objectDetectorExecutor.shutdown()
        }
    }

    Surface(modifier = Modifier.fillMaxSize(), color = Color(0xFF090B10)) {
        Column(
            modifier = Modifier.fillMaxSize().padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(
                    "Blur Video",
                    style = MaterialTheme.typography.headlineMedium,
                    color = Color.White
                )
                Text(
                    "LIVE CAMERA · TAP TO FOCUS · VIDEO RECORDING",
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFF9BA8BC)
                )
            }

            Box(
                modifier = Modifier.weight(1f).fillMaxWidth()
                    .clip(RoundedCornerShape(26.dp))
                    .background(Color(0xFF171C26))
            ) {
                if (hasCameraPermission) {
                    AndroidView(
                        factory = { previewView },
                        modifier = Modifier.fillMaxSize(),
                        update = { view ->
                            view.setOnTouchListener { _, event ->
                                if (event.actionMasked == MotionEvent.ACTION_UP) {
                                    val activeCamera = camera
                                    if (activeCamera != null) {
                                        val point = view.meteringPointFactory.createPoint(
                                            event.x,
                                            event.y
                                        )
                                        val action = FocusMeteringAction.Builder(
                                            point,
                                            FocusMeteringAction.FLAG_AF or
                                                FocusMeteringAction.FLAG_AE
                                        ).disableAutoCancel().build()

                                        focusMarker = Offset(event.x, event.y)
                                        focusStatus = "Focusing…"
                                        val future = activeCamera.cameraControl
                                            .startFocusAndMetering(action)
                                        future.addListener({
                                            focusStatus = try {
                                                if (future.get().isFocusSuccessful) {
                                                    "Focus locked at tapped point"
                                                } else {
                                                    "Focus requested; tap another point to retry"
                                                }
                                            } catch (_: Exception) {
                                                "Focus request failed; tap to retry"
                                            }
                                        }, ContextCompat.getMainExecutor(context))
                                    } else {
                                        focusStatus = "Camera is not ready"
                                    }
                                }
                                true
                            }
                        }
                    )

                    Canvas(modifier = Modifier.fillMaxSize()) {
                        trackedBox?.let { box ->
                            val left = box.left.coerceIn(0f, size.width)
                            val top = box.top.coerceIn(0f, size.height)
                            val right = box.right.coerceIn(0f, size.width)
                            val bottom = box.bottom.coerceIn(0f, size.height)
                            if (right > left && bottom > top) {
                                drawRect(
                                    color = Color(0xFF65E6A5),
                                    topLeft = Offset(left, top),
                                    size = androidx.compose.ui.geometry.Size(
                                        right - left,
                                        bottom - top
                                    ),
                                    style = Stroke(width = 2.5.dp.toPx())
                                )
                            }
                        }
                        focusMarker?.let { point ->
                            drawCircle(
                                color = Color.White,
                                radius = 29.dp.toPx(),
                                center = point,
                                style = Stroke(width = 2.dp.toPx())
                            )
                            drawCircle(
                                color = Color(0xFF56D69A),
                                radius = 4.dp.toPx(),
                                center = point
                            )
                        }
                    }

                    Text(
                        "TAP TO FOCUS",
                        modifier = Modifier.align(Alignment.BottomStart).padding(14.dp)
                            .clip(RoundedCornerShape(50))
                            .background(Color(0xAA090B10))
                            .padding(horizontal = 11.dp, vertical = 7.dp),
                        color = Color.White,
                        style = MaterialTheme.typography.labelSmall
                    )
                    Text(
                        if (blurEnabled) "BLUR ON" else "BLUR OFF",
                        modifier = Modifier.align(Alignment.TopEnd).padding(14.dp)
                            .clip(RoundedCornerShape(50))
                            .background(Color(0xAA090B10))
                            .padding(horizontal = 11.dp, vertical = 7.dp),
                        color = if (blurEnabled) Color(0xFF75E5B2) else Color.White,
                        style = MaterialTheme.typography.labelSmall
                    )
                } else {
                    Column(
                        modifier = Modifier.align(Alignment.Center).padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text("Camera access is required for the preview.", color = Color.White)
                        Button(onClick = {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        }) {
                            Text("Allow camera")
                        }
                    }
                }
            }

            Column(
                modifier = Modifier.fillMaxWidth()
                    .clip(RoundedCornerShape(20.dp))
                    .background(Color(0xFF171C26))
                    .padding(15.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        Modifier.size(8.dp).clip(CircleShape)
                            .background(if (blurEnabled) Color(0xFF56D69A) else Color(0xFF8490A3))
                    )
                    Spacer(Modifier.size(8.dp))
                    Text(
                        if (blurEnabled) "Segmentation: active" else "Segmentation: off · direct preview",
                        color = Color.White,
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
                Text(
                    "Camera: $cameraStatus",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Text(
                    "Segmentation model: $segmentationEngineStatus",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Text(
                    "Object tracking: $trackingStatus",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                if (blurEnabled) {
                    Text(
                        "Depth model: $depthEngineStatus",
                        color = Color(0xFF9BA8BC),
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        "Depth is relative, not measured in metres",
                        color = Color(0xFF9BA8BC),
                        style = MaterialTheme.typography.bodySmall
                    )
                }
                Text(
                    "Focus: $focusStatus",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Text(
                    "Processed masks: $processedFrames",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        enabled = !activeRecording && !recordingRequested,
                        onClick = {
                            blurEnabled = !blurEnabled
                            trackingStatus = if (blurEnabled) "Off" else "Searching…"
                            segmentationEngineStatus = if (blurEnabled) "Off" else "Loading detailed segmentation…"
                            depthEngineStatus = if (blurEnabled) "Off" else "Loading MiDaS depth model…"
                            trackedBox = null
                            focusMarker = null
                            focusStatus = "Tap the preview to focus"
                            cameraStatus = "Updating camera pipeline…"
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Text(if (blurEnabled) "Turn blur off" else "Turn blur on")
                    }
                    Button(
                        onClick = {
                            if (recordingReference.get() != null) {
                                recordingReference.get()?.stop()
                                recordingStatus = "Saving recording…"
                            } else if (!recordingRequested) {
                                if (
                                    ContextCompat.checkSelfPermission(
                                        context,
                                        Manifest.permission.RECORD_AUDIO
                                    ) == PackageManager.PERMISSION_GRANTED
                                ) {
                                    requestedAudio = true
                                    recordingRequested = true
                                } else {
                                    audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                }
                            }
                        },
                        enabled = hasCameraPermission,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text(
                            when {
                                activeRecording -> "Stop recording"
                                recordingRequested -> "Preparing…"
                                else -> "Record video"
                            }
                        )
                    }
                }
                if (focusMarker != null) {
                    Button(
                        onClick = {
                            camera?.cameraControl?.cancelFocusAndMetering()
                            focusMarker = null
                            focusStatus = "Continuous autofocus"
                        },
                        enabled = !activeRecording
                    ) {
                        Text("Unlock focus")
                    }
                }
                Text(
                    if (activeRecording) {
                        "● REC $recordingDuration · $recordingStatus"
                    } else {
                        recordingStatus
                    },
                    color = if (activeRecording) Color(0xFFFF7474) else Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Text(
                    if (blurEnabled) {
                        "The saved MP4 uses the same GPU blur effect as the live preview."
                    } else {
                        "Clear mode records the normal camera feed. Turn blur on before recording to save the blurred result."
                    },
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
            }
        }
    }

    DisposableEffect(
        lifecycleOwner, hasCameraPermission, blurEnabled, recordingRequested, previewView
    ) {
        if (!hasCameraPermission) {
            camera = null
            videoCapture = null
            onDispose {
                recordingReference.getAndSet(null)?.stop()
            }
        } else {
            var cameraProvider: ProcessCameraProvider? = null
            var analyzer: PortraitSegmentationAnalyzer? = null
            var processor: PortraitBlurProcessor? = null
            var disposed = false

            val providerFuture = ProcessCameraProvider.getInstance(context)
            providerFuture.addListener({
                if (disposed) return@addListener
                try {
                    val provider = providerFuture.get()
                    cameraProvider = provider

                    // Wait for PreviewView to be measured before binding. A null
                    // PreviewView.viewPort silently leaves ImageAnalysis with a
                    // different crop from the visible FILL_CENTER preview.
                    fun bindWhenPreviewIsReady() {
                        if (disposed) return
                        if (previewView.width <= 0 || previewView.height <= 0) {
                            previewView.postOnAnimation { bindWhenPreviewIsReady() }
                            return
                        }

                        try {
                            provider.unbindAll()
                            val rotation = previewView.display?.rotation ?: Surface.ROTATION_0
                            val viewPort = ViewPort.Builder(
                                Rational(previewView.width, previewView.height),
                                rotation
                            )
                                .setScaleType(ViewPort.FILL_CENTER)
                                .build()

                            val preview = Preview.Builder()
                                .setTargetRotation(rotation)
                                .build()
                                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

                            // FHD recording; blur stays GPU accelerated. Attach the
                            // encoder output only while recording is requested.
                            val video = if (recordingRequested) {
                                val recorder = Recorder.Builder()
                                    .setQualitySelector(QualitySelector.from(Quality.FHD))
                                    .build()
                                VideoCapture.Builder(recorder)
                                    .setTargetRotation(rotation)
                                    .build()
                            } else {
                                null
                            }

                            val groupBuilder = UseCaseGroup.Builder()
                            groupBuilder.setViewPort(viewPort)
                            groupBuilder.addUseCase(preview)
                            video?.let { groupBuilder.addUseCase(it) }

                            if (blurEnabled) {
                                val activeProcessor = PortraitBlurProcessor()
                                processor = activeProcessor
                                val effectTargets = if (video != null) {
                                    CameraEffect.PREVIEW or CameraEffect.VIDEO_CAPTURE
                                } else {
                                    CameraEffect.PREVIEW
                                }
                                val effect = PortraitBlurEffect(
                                    effectTargets,
                                    context.mainExecutor,
                                    activeProcessor
                                ) { error ->
                                    cameraStatus = "Blur pipeline failed: ${error.message ?: error.javaClass.simpleName}"
                                }
                                groupBuilder.addEffect(effect)

                                val activeAnalyzer = PortraitSegmentationAnalyzer(
                                    context = context.applicationContext,
                                    callbackExecutor = analysisExecutor,
                                    objectDetectorExecutor = objectDetectorExecutor,
                                    mainExecutor = context.mainExecutor,
                                    previewView = previewView,
                                    onEngineStatus = { status ->
                                        context.mainExecutor.execute {
                                            segmentationEngineStatus = status
                                        }
                                    },
                                    onDepthStatus = { status ->
                                        context.mainExecutor.execute { depthEngineStatus = status }
                                    },
                                    onDepth = { bytes, width, height ->
                                        if (bytes == null) activeProcessor.clearDepth()
                                        else activeProcessor.submitDepth(bytes, width, height)
                                    },
                                    onMask = { bytes, width, height ->
                                        activeProcessor.submitMask(bytes, width, height)
                                    },
                                    onProgress = { count ->
                                        context.mainExecutor.execute { processedFrames = count }
                                    },
                                    onTracking = { status, box ->
                                        context.mainExecutor.execute {
                                            if (blurEnabled) {
                                                trackingStatus = status
                                                trackedBox = box
                                            }
                                        }
                                    }
                                )
                                analyzer = activeAnalyzer

                                val analysis = ImageAnalysis.Builder()
                                    .setTargetResolution(Size(640, 480))
                                    .setTargetRotation(rotation)
                                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                                    .build()
                                    .also { it.setAnalyzer(analysisExecutor, activeAnalyzer) }
                                groupBuilder.addUseCase(analysis)
                            }

                            val boundCamera = provider.bindToLifecycle(
                                lifecycleOwner,
                                CameraSelector.DEFAULT_BACK_CAMERA,
                                groupBuilder.build()
                            )
                            camera = boundCamera
                            videoCapture = video
                            cameraStatus = if (blurEnabled) {
                                "Camera ready · aligned blur pipeline enabled"
                            } else {
                                "Camera ready"
                            }
                        } catch (error: Exception) {
                            cameraStatus = "Camera setup failed: ${error.message ?: "unknown error"}"
                            camera = null
                            videoCapture = null
                            recordingRequested = false
                            android.util.Log.e("BlurVideo", "Unable to bind camera use cases", error)
                        }
                    }

                    bindWhenPreviewIsReady()
                } catch (error: Exception) {
                    cameraStatus = "Camera setup failed: ${error.message ?: "unknown error"}"
                    camera = null
                    videoCapture = null
                    recordingRequested = false
                    android.util.Log.e("BlurVideo", "Unable to get camera provider", error)
                }
            }, context.mainExecutor)

            onDispose {
                disposed = true
                cameraProvider?.unbindAll()
                analyzer?.close()
                processor?.release()
                camera = null
                videoCapture = null
                recordingReference.getAndSet(null)?.stop()
                activeRecording = false
            }
        }
    }
}

private data class TrackedObjectBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

private class PortraitSegmentationAnalyzer(
    context: android.content.Context,
    private val callbackExecutor: ExecutorService,
    private val objectDetectorExecutor: ExecutorService,
    private val mainExecutor: Executor,
    private val previewView: PreviewView,
    private val onEngineStatus: (String) -> Unit,
    private val onDepthStatus: (String) -> Unit,
    private val onDepth: (ByteArray?, Int, Int) -> Unit,
    private val onMask: (ByteArray, Int, Int) -> Unit,
    private val onProgress: (Int) -> Unit,
    private val onTracking: (String, TrackedObjectBox?) -> Unit
) : ImageAnalysis.Analyzer {
    private val imageTransformFactory = ImageProxyTransformFactory().apply {
        setUsingCropRect(true)
        setUsingRotationDegrees(true)
    }
    private val segmenter = Segmentation.getClient(
        SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
            .enableRawSizeMask()
            .build()
    )
    private val depthEstimator = MiDaSDepthEstimator(
        context = context,
        onStatus = onDepthStatus,
        onDepth = onDepth
    )
    private val advancedSegmenter = MediaPipePortraitSegmenter(
        context = context,
        inferenceExecutor = callbackExecutor,
        onStatus = onEngineStatus,
        onFailure = { message ->
            mainExecutor.execute { onEngineStatus(message) }
        }
    )
    private val mediaPipeObjectDetector = MediaPipeObjectDetector(
        context = context,
        inferenceExecutor = objectDetectorExecutor,
        onStatus = { status ->
            mainExecutor.execute { if (!closed.get()) onTracking(status, null) }
        }
    )
    private val objectDetector = ObjectDetection.getClient(
        ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .enableClassification()
            .build()
    )
    private val processing = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private var completedFrames = 0
    private var analyzedFrames = 0
    @Volatile private var hasTrackedObject = false
    private var previousMask: ByteArray? = null
    private var previousMaskWidth = 0
    private var previousMaskHeight = 0
    private var smoothedTrackingBox: TrackedObjectBox? = null
    private var lastTrackingId: Int? = null
    private var missedObjectFrames = 0

    override fun analyze(imageProxy: androidx.camera.core.ImageProxy) {
        if (
            closed.get() ||
            !processing.compareAndSet(false, true)
        ) {
            imageProxy.close()
            return
        }

        val rotation = imageProxy.imageInfo.rotationDegrees
        val bitmap = try {
            imageProxyToBitmap(imageProxy)
        } catch (error: Exception) {
            processing.set(false)
            imageProxy.close()
            android.util.Log.w("BlurVideo", "Unable to convert camera RGBA frame", error)
            return
        }
        val input = try {
            InputImage.fromBitmap(bitmap, rotation)
        } catch (error: Exception) {
            processing.set(false)
            imageProxy.close()
            if (!bitmap.isRecycled) bitmap.recycle()
            android.util.Log.w("BlurVideo", "Unable to prepare ML input", error)
            return
        }

        val runObjectDetection =
            analyzedFrames++ % OBJECT_DETECTION_INTERVAL == 0
        val analysisOutputTransform = if (runObjectDetection) {
            runCatching { imageTransformFactory.getOutputTransform(imageProxy) }.getOrNull()
        } else {
            null
        }
        val remainingTasks = AtomicInteger(if (runObjectDetection) 2 else 1)
        val finishTask: () -> Unit = {
            if (remainingTasks.decrementAndGet() == 0) {
                processing.set(false)
                imageProxy.close()
                if (!bitmap.isRecycled) bitmap.recycle()
            }
        }

        val publishMask: (ByteArray, Int, Int) -> Unit = { uprightBytes, maskWidth, maskHeight ->
            try {
                val sensorMask = rotateMaskToSensor(
                    uprightBytes,
                    maskWidth,
                    maskHeight,
                    rotation
                )
                val stableMask = stabilizeMask(
                    sensorMask.bytes,
                    sensorMask.width,
                    sensorMask.height
                )
                onMask(stableMask, sensorMask.width, sensorMask.height)
                completedFrames++
                if (completedFrames % DEPTH_INTERVAL == 0) {
                    depthEstimator.submit(
                        bitmap,
                        stableMask,
                        sensorMask.width,
                        sensorMask.height
                    )
                }
                if (completedFrames % 10 == 0) onProgress(completedFrames)
            } catch (error: Exception) {
                android.util.Log.w("BlurVideo", "Unable to prepare segmentation mask", error)
            }
        }

        val advancedAccepted = advancedSegmenter.submit(
            sourceBitmap = bitmap,
            rotationDegrees = rotation,
            onMask = publishMask,
            onComplete = finishTask
        )

        if (!advancedAccepted) {
            try {
                segmenter.process(input)
                    .addOnSuccessListener(callbackExecutor) { mask ->
                        if (closed.get()) return@addOnSuccessListener
                        try {
                            val maskWidth = mask.width
                            val maskHeight = mask.height
                            val values = mask.buffer.duplicate()
                                .order(ByteOrder.nativeOrder())
                                .apply { rewind() }
                                .asFloatBuffer()
                            val uprightBytes = ByteArray(maskWidth * maskHeight)
                            for (index in uprightBytes.indices) {
                                uprightBytes[index] =
                                    (values.get().coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
                            }
                            publishMask(uprightBytes, maskWidth, maskHeight)
                        } catch (error: Exception) {
                            android.util.Log.w("BlurVideo", "Unable to prepare segmentation mask", error)
                        }
                    }
                    .addOnFailureListener(callbackExecutor) { error ->
                        android.util.Log.w("BlurVideo", "Person segmentation failed", error)
                    }
                    .addOnCompleteListener(callbackExecutor) { finishTask() }
            } catch (error: Exception) {
                android.util.Log.w("BlurVideo", "Unable to start segmentation", error)
                finishTask()
            }
        }

        if (runObjectDetection) {
            val acceptedByMediaPipe = mediaPipeObjectDetector.submit(
                sourceBitmap = bitmap,
                rotationDegrees = rotation
            ) { detections ->
                // null means EfficientDet was already busy and intentionally
                // skipped this frame. Release the CameraX task without
                // replacing a still-valid tracking result or invoking ML Kit.
                if (detections == null) {
                    finishTask()
                    return@submit
                }
                hasTrackedObject = detections.isNotEmpty()
                val ranked = detections.sortedByDescending { it.score }
                val status = if (ranked.isEmpty()) {
                    "No object detected"
                } else {
                    "Objects: " + ranked.take(3).joinToString(" · ") {
                        "${it.label} ${(it.score * 100f).toInt()}%"
                    }
                }
                mainExecutor.execute {
                    try {
                        if (closed.get()) return@execute
                        if (ranked.isEmpty()) {
                            if (smoothedTrackingBox != null && missedObjectFrames < 2) {
                                missedObjectFrames++
                                onTracking("Reacquiring object…", smoothedTrackingBox)
                            } else {
                                missedObjectFrames = 0
                                smoothedTrackingBox = null
                                lastTrackingId = null
                                onTracking(status, null)
                            }
                        } else {
                            val prominent = ranked.firstOrNull {
                                it.label.equals("person", ignoreCase = true)
                            } ?: ranked.first()
                            val targetTransform = previewView.outputTransform
                            val box = if (
                                analysisOutputTransform != null && targetTransform != null
                            ) {
                                runCatching {
                                    val rect = RectF(prominent.bounds)
                                    CoordinateTransform(
                                        analysisOutputTransform,
                                        targetTransform
                                    ).mapRect(rect)
                                    val current = TrackedObjectBox(
                                        rect.left, rect.top, rect.right, rect.bottom
                                    )
                                    val identity = prominent.label.hashCode()
                                    val previous = if (lastTrackingId == identity) {
                                        smoothedTrackingBox
                                    } else null
                                    val smoothed = if (previous == null) current else {
                                        TrackedObjectBox(
                                            previous.left * 0.35f + current.left * 0.65f,
                                            previous.top * 0.35f + current.top * 0.65f,
                                            previous.right * 0.35f + current.right * 0.65f,
                                            previous.bottom * 0.35f + current.bottom * 0.65f
                                        )
                                    }
                                    lastTrackingId = identity
                                    smoothedTrackingBox = smoothed
                                    smoothed
                                }.getOrNull()
                            } else null
                            missedObjectFrames = 0
                            if (box == null) smoothedTrackingBox = null
                            onTracking(status, box)
                        }
                    } finally {
                        finishTask()
                    }
                }
            }

            if (!acceptedByMediaPipe) {
                // Model still loading or busy: use the old detector for this frame.
                try {
                    objectDetector.process(input)
                        .addOnSuccessListener(callbackExecutor) { objects ->
                            if (closed.get()) {
                                finishTask()
                                return@addOnSuccessListener
                            }
                            val prominent = objects.firstOrNull()
                            if (prominent == null) {
                                hasTrackedObject = false
                                mainExecutor.execute {
                                    try {
                                        if (!closed.get()) {
                                            smoothedTrackingBox = null
                                            lastTrackingId = null
                                            onTracking("No object detected · ML Kit fallback", null)
                                        }
                                    } finally { finishTask() }
                                }
                            } else {
                                hasTrackedObject = true
                                val detectedBounds = RectF(prominent.boundingBox)
                                val label = prominent.labels.maxByOrNull { it.confidence }?.text
                                    ?: "Object"
                                mainExecutor.execute {
                                    try {
                                        if (closed.get()) return@execute
                                        val targetTransform = previewView.outputTransform
                                        val box = if (
                                            analysisOutputTransform != null && targetTransform != null
                                        ) {
                                            runCatching {
                                                val rect = RectF(detectedBounds)
                                                CoordinateTransform(
                                                    analysisOutputTransform,
                                                    targetTransform
                                                ).mapRect(rect)
                                                TrackedObjectBox(
                                                    rect.left, rect.top, rect.right, rect.bottom
                                                )
                                            }.getOrNull()
                                        } else null
                                        if (box == null) {
                                            smoothedTrackingBox = null
                                            lastTrackingId = null
                                        } else {
                                            val identity = label.hashCode()
                                            val previous = if (lastTrackingId == identity) {
                                                smoothedTrackingBox
                                            } else null
                                            smoothedTrackingBox = if (previous == null) box else {
                                                TrackedObjectBox(
                                                    previous.left * 0.35f + box.left * 0.65f,
                                                    previous.top * 0.35f + box.top * 0.65f,
                                                    previous.right * 0.35f + box.right * 0.65f,
                                                    previous.bottom * 0.35f + box.bottom * 0.65f
                                                )
                                            }
                                            lastTrackingId = identity
                                        }
                                        onTracking("ML Kit fallback · $label", smoothedTrackingBox)
                                    } finally { finishTask() }
                                }
                            }
                        }
                        .addOnFailureListener(callbackExecutor) { error ->
                            android.util.Log.w("BlurVideo", "ML Kit object fallback failed", error)
                            hasTrackedObject = false
                            mainExecutor.execute {
                                try {
                                    if (!closed.get()) onTracking("Object detector unavailable", null)
                                } finally { finishTask() }
                            }
                        }
                } catch (error: Exception) {
                    android.util.Log.w("BlurVideo", "Unable to start ML Kit fallback", error)
                    mainExecutor.execute {
                        try {
                            if (!closed.get()) onTracking("Object detector unavailable", null)
                        } finally { finishTask() }
                    }
                }
            }
        }
    }

    private fun imageProxyToBitmap(
        imageProxy: androidx.camera.core.ImageProxy
    ): Bitmap {
        require(imageProxy.planes.isNotEmpty()) { "RGBA ImageProxy has no planes" }
        val plane = imageProxy.planes[0]
        val rowBytes = imageProxy.width * 4
        val source = plane.buffer.duplicate()
        val packed = ByteBuffer.allocateDirect(rowBytes * imageProxy.height)

        for (row in 0 until imageProxy.height) {
            val rowStart = row * plane.rowStride
            source.position(rowStart)
            source.limit(rowStart + rowBytes)
            packed.put(source)
            source.limit(source.capacity())
        }
        packed.flip()

        return Bitmap.createBitmap(
            imageProxy.width,
            imageProxy.height,
            Bitmap.Config.ARGB_8888
        ).apply {
            copyPixelsFromBuffer(packed)
        }
    }

    /**
     * Reduce one-frame confidence flicker while responding quickly to real
     * silhouette changes. Large deltas use a high new-frame weight to avoid
     * leaving a long ghost behind a moving person.
     */
    private fun stabilizeMask(bytes: ByteArray, width: Int, height: Int): ByteArray {
        val previous = previousMask
        if (
            previous == null ||
            previous.size != bytes.size ||
            previousMaskWidth != width ||
            previousMaskHeight != height
        ) {
            previousMask = bytes.copyOf()
            previousMaskWidth = width
            previousMaskHeight = height
            return bytes
        }

        val result = ByteArray(bytes.size)
        for (index in bytes.indices) {
            val current = bytes[index].toInt() and 0xFF
            val old = previous[index].toInt() and 0xFF
            val delta = abs(current - old)
            val response = when {
                delta > 112 -> 0.92f
                delta > 40 -> 0.72f
                else -> 0.42f
            }
            result[index] = (old + (current - old) * response)
                .toInt()
                .coerceIn(0, 255)
                .toByte()
        }
        previousMask = result
        return result
    }

    private fun rotateMaskToSensor(
        bytes: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): MaskFrameData {
        val rotation = ((rotationDegrees % 360) + 360) % 360
        if (rotation == 0) return MaskFrameData(bytes, width, height)

        if (rotation == 180) {
            val output = ByteArray(bytes.size)
            for (y in 0 until height) {
                for (x in 0 until width) {
                    output[y * width + x] =
                        bytes[(height - 1 - y) * width + (width - 1 - x)]
                }
            }
            return MaskFrameData(output, width, height)
        }

        if (rotation != 90 && rotation != 270) {
            return MaskFrameData(bytes, width, height)
        }

        // ML Kit sees an upright image; the OES camera texture remains in
        // sensor orientation. Rotate only the small mask back on the CPU.
        val rawWidth = height
        val rawHeight = width
        val output = ByteArray(rawWidth * rawHeight)
        for (y in 0 until rawHeight) {
            for (x in 0 until rawWidth) {
                val sourceX: Int
                val sourceY: Int
                if (rotation == 90) {
                    sourceX = rawHeight - 1 - y
                    sourceY = x
                } else {
                    sourceX = y
                    sourceY = rawWidth - 1 - x
                }
                output[y * rawWidth + x] = bytes[sourceY * width + sourceX]
            }
        }
        return MaskFrameData(output, rawWidth, rawHeight)
    }

    fun close() {
        if (closed.compareAndSet(false, true)) {
            depthEstimator.close()
            mediaPipeObjectDetector.close()
            advancedSegmenter.close()
            segmenter.close()
            objectDetector.close()
            previousMask = null
            smoothedTrackingBox = null
        }
    }

    private data class MaskFrameData(
        val bytes: ByteArray,
        val width: Int,
        val height: Int
    )

    companion object {
        private const val OBJECT_DETECTION_INTERVAL = 4
        private const val DEPTH_INTERVAL = 4
    }
}

