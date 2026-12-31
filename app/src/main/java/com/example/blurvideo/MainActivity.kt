package com.example.blurvideo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Size
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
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
import androidx.lifecycle.LifecycleOwner
import com.example.blurvideo.ui.theme.BlurVideoTheme
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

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

    val blurSurface = remember { PortraitBlurSurface(context) }

    Surface(modifier = Modifier.fillMaxSize(), color = Color(0xFF090B10)) {
        Column(
            modifier = Modifier.fillMaxSize().padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Blur Video", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                Text(
                    "LIVE PORTRAIT · SINGLE-FRAME COMPOSITOR",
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
                    AndroidView(
                        factory = { blurSurface },
                        modifier = Modifier.fillMaxSize()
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
                        "Segmentation: ${if (processedFrames > 0) "running" else "starting"}",
                        color = Color.White
                    )
                }
                Text(
                    "Processed frames: $processedFrames",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
                Button(onClick = {
                    blurEnabled = !blurEnabled
                    blurSurface.setBlurEnabled(blurEnabled)
                }) {
                    Text(if (blurEnabled) "Turn background blur off" else "Turn background blur on")
                }
                Text(
                    "The camera image and segmentation mask are now composited from the same frame " +
                        "in one OpenGL pass. Preview only; recording is not implemented.",
                    color = Color(0xFF9BA8BC),
                    style = MaterialTheme.typography.bodySmall
                )
            }
        }
    }

    DisposableEffect(lifecycleOwner, blurSurface, hasCameraPermission) {
        if (!hasCameraPermission) {
            onDispose { }
        } else {
            val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
            var cameraProvider: ProcessCameraProvider? = null
            val analyzer = PersonSegmentationAnalyzer(
                onFrame = { bitmap, mask, maskWidth, maskHeight ->
                    blurSurface.submitFrame(bitmap, mask, maskWidth, maskHeight)
                },
                onProgress = { processedFrames += 10 }
            )
            var disposed = false
            val listener = Runnable {
                if (disposed) return@Runnable
                val provider = cameraProviderFuture.get()
                cameraProvider = provider
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                    .build()
                    .also { it.setAnalyzer(AnalysisExecutor.instance, analyzer) }

                try {
                    provider.unbindAll()
                    provider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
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
                blurSurface.release()
            }
        }
    }
}

private object AnalysisExecutor {
    val instance = Executors.newSingleThreadExecutor()
}

private class PersonSegmentationAnalyzer(
    private val onFrame: (Bitmap, ByteArray, Int, Int) -> Unit,
    private val onProgress: () -> Unit
) : ImageAnalysis.Analyzer {
    private val segmenter = Segmentation.getClient(
        SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
            .build()
    )
    private val processing = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private var completedFrames = 0

    override fun analyze(imageProxy: androidx.camera.core.ImageProxy) {
        val mediaImage = imageProxy.image
        if (mediaImage == null || closed.get() || !processing.compareAndSet(false, true)) {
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
                    if (closed.get()) return@addOnSuccessListener
                    try {
                        val rawBitmap = imageProxy.toBitmap()
                        val rotation = imageProxy.imageInfo.rotationDegrees
                        val uprightBitmap = rotateBitmap(rawBitmap, rotation)
                        if (uprightBitmap !== rawBitmap) rawBitmap.recycle()

                        val maskWidth = mask.width
                        val maskHeight = mask.height
                        val values = mask.buffer.duplicate()
                            .order(ByteOrder.nativeOrder())
                            .asFloatBuffer()
                        val maskBytes = ByteArray(maskWidth * maskHeight)
                        for (index in maskBytes.indices) {
                            val confidence = values.get().coerceIn(0f, 1f)
                            maskBytes[index] = (confidence * 255f).toInt().toByte()
                        }

                        onFrame(uprightBitmap, maskBytes, maskWidth, maskHeight)
                        completedFrames++
                        if (completedFrames % 10 == 0) onProgress()
                    } catch (error: Exception) {
                        android.util.Log.w("BlurVideo", "Unable to prepare GPU frame", error)
                    }
                }
                .addOnFailureListener { error ->
                    android.util.Log.w("BlurVideo", "Person segmentation failed", error)
                }
                .addOnCompleteListener {
                    processing.set(false)
                    imageProxy.close()
                }
        } catch (error: Exception) {
            processing.set(false)
            imageProxy.close()
            android.util.Log.w("BlurVideo", "Unable to prepare segmentation input", error)
        }
    }

    private fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    fun close() {
        closed.set(true)
        segmenter.close()
    }
}
