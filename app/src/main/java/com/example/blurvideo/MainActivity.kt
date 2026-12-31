package com.example.blurvideo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RenderEffect
import android.graphics.Shader
import android.os.Bundle
import android.widget.FrameLayout
import android.widget.ImageView
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import com.example.blurvideo.ui.theme.BlurVideoTheme
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.SegmentationMask
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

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
private fun BlurVideoScreen(lifecycleOwner: androidx.lifecycle.LifecycleOwner) {
    val context = LocalContext.current
    var processedFrames by remember { mutableIntStateOf(0) }
    var blurEnabled by remember { mutableStateOf(true) }
    var hasCameraPermission by remember {
        mutableStateOf(
            context.checkSelfPermission(Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }

    Surface(modifier = Modifier.fillMaxSize(), color = Color(0xFF090B10)) {
        Column(
            modifier = Modifier.fillMaxSize().padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Blur Video", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                Text(
                    "LIVE PORTRAIT · PHASE 2",
                    style = MaterialTheme.typography.labelMedium,
                    color = Color(0xFF9BA8BC)
                )
            }

            Box(
                modifier = Modifier.weight(1f).fillMaxWidth()
                    .clip(RoundedCornerShape(28.dp))
                    .background(Color(0xFF171C26))
            ) {
                if (hasCameraPermission) {
                    CameraPreview(
                        modifier = Modifier.fillMaxSize(),
                        lifecycleOwner = lifecycleOwner,
                        blurEnabled = blurEnabled,
                        onSegmentationFrame = { processedFrames += 10 }
                    )
                } else {
                    Column(
                        modifier = Modifier.align(Alignment.Center).padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text("Camera access is needed for the live preview.", color = Color.White)
                        Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                            Text("Allow camera")
                        }
                    }
                }
                Text(
                    "REAR CAMERA · 1×",
                    modifier = Modifier.align(Alignment.TopStart).padding(14.dp)
                        .clip(RoundedCornerShape(50)).background(Color(0xAA090B10))
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                    color = Color.White,
                    style = MaterialTheme.typography.labelMedium
                )
            }

            Column(
                modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp))
                    .background(Color(0xFF171C26)).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(Color(0xFF56D69A)))
                    Spacer(Modifier.size(8.dp))
                    Text(
                        "Foreground extraction: ${if (processedFrames > 0) "running" else "starting"}",
                        color = Color.White
                    )
                }
                Text(
                    "Processed frames: $processedFrames",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Button(onClick = { blurEnabled = !blurEnabled }) {
                    Text(if (blurEnabled) "Turn background blur off" else "Turn background blur on")
                }
                Text(
                    "Phase 2 separates the sharp foreground from a GPU-blurred camera preview. " +
                        "This is a preview effect only; recording is not implemented yet.",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
            }
        }
    }
}

@Composable
private fun CameraPreview(
    modifier: Modifier = Modifier,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    blurEnabled: Boolean,
    onSegmentationFrame: () -> Unit
) {
    val context = LocalContext.current
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    val foregroundView = remember {
        ImageView(context).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            adjustViewBounds = false
        }
    }
    val previewContainer = remember {
        FrameLayout(context).apply {
            addView(
                previewView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            )
            addView(
                foregroundView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            )
        }
    }
    val analyzer = remember {
        PersonSegmentationAnalyzer(
            onForegroundBitmap = { bitmap ->
                foregroundView.post {
                    foregroundView.setImageBitmap(bitmap)
                }
            },
            onProgress = onSegmentationFrame
        )
    }

    previewView.setRenderEffect(
        if (blurEnabled) RenderEffect.createBlurEffect(
            22f,
            22f,
            Shader.TileMode.CLAMP
        ) else null
    )

    DisposableEffect(lifecycleOwner, previewView, analyzer) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        var cameraProvider: ProcessCameraProvider? = null
        var disposed = false

        val listener = Runnable {
            if (disposed) return@Runnable
            val provider = cameraProviderFuture.get()
            cameraProvider = provider
            val preview = Preview.Builder()
                .setTargetResolution(android.util.Size(640, 480))
                .build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(android.util.Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { it.setAnalyzer(ExecutorsHolder.analysisExecutor, analyzer) }

            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis
                )
            } catch (error: Exception) {
                android.util.Log.e("BlurVideo", "Unable to bind rear camera", error)
            }
        }
        cameraProviderFuture.addListener(listener, context.mainExecutor)

        onDispose {
            disposed = true
            cameraProvider?.unbindAll()
            analyzer.close()
            foregroundView.setImageDrawable(null)
        }
    }

    AndroidView(factory = { previewContainer }, modifier = modifier)
}

private object ExecutorsHolder {
    val analysisExecutor = Executors.newSingleThreadExecutor()
}

private class PersonSegmentationAnalyzer(
    private val onForegroundBitmap: (Bitmap) -> Unit,
    private val onProgress: () -> Unit
) : ImageAnalysis.Analyzer {
    private val options = SelfieSegmenterOptions.Builder()
        .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
        .build()
    private val segmenter = Segmentation.getClient(options)
    private val isProcessing = AtomicBoolean(false)
    private val completedFrames = AtomicInteger(0)

    override fun analyze(imageProxy: androidx.camera.core.ImageProxy) {
        val mediaImage = imageProxy.image
        if (mediaImage == null || !isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val input = InputImage.fromMediaImage(
                mediaImage,
                imageProxy.imageInfo.rotationDegrees
            )
            segmenter.process(input)
                .addOnSuccessListener { mask ->
                    try {
                        val sourceBitmap = imageProxy.toBitmap()
                        val foreground = applyForegroundMask(sourceBitmap, mask)
                        val rotation = imageProxy.imageInfo.rotationDegrees
                        val displayBitmap = rotateBitmap(foreground, rotation)
                        onForegroundBitmap(displayBitmap)
                        if (completedFrames.incrementAndGet() % 10 == 0) {
                            onProgress()
                        }
                    } catch (error: Exception) {
                        android.util.Log.w("BlurVideo", "Unable to compose foreground frame", error)
                    }
                }
                .addOnFailureListener { error ->
                    android.util.Log.w("BlurVideo", "Person segmentation failed", error)
                }
                .addOnCompleteListener {
                    isProcessing.set(false)
                    imageProxy.close()
                }
        } catch (error: Exception) {
            isProcessing.set(false)
            imageProxy.close()
            android.util.Log.w("BlurVideo", "Unable to prepare segmentation input", error)
        }
    }

    private fun applyForegroundMask(
        source: Bitmap,
        mask: SegmentationMask
    ): Bitmap {
        val width = source.width
        val height = source.height
        val maskWidth = mask.width
        val maskHeight = mask.height
        val maskFloats = mask.buffer.duplicate()
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        val maskValues = FloatArray(maskWidth * maskHeight)
        maskFloats.get(maskValues)

        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)

        for (y in 0 until height) {
            val maskY = (y * maskHeight / height).coerceIn(0, maskHeight - 1)
            for (x in 0 until width) {
                val maskX = (x * maskWidth / width).coerceIn(0, maskWidth - 1)
                val confidence = maskValues[maskY * maskWidth + maskX].coerceIn(0f, 1f)
                // A soft transition reduces harsh, jagged edges around hair and shoulders.
                val alpha = ((confidence - 0.25f) / 0.55f).coerceIn(0f, 1f)
                val smoothAlpha = alpha * alpha * (3f - 2f * alpha)
                val original = pixels[y * width + x]
                pixels[y * width + x] = (original and 0x00FFFFFF) or
                    ((smoothAlpha * 255f).toInt().coerceIn(0, 255) shl 24)
            }
        }

        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, width, 0, 0, width, height)
        }
    }

    private fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(
            bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
        )
    }

    fun close() {
        segmenter.close()
    }
}
