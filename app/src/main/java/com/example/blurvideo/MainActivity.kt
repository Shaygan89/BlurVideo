package com.example.blurvideo

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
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
import androidx.compose.foundation.layout.height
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import com.example.blurvideo.ui.theme.BlurVideoTheme
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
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
private fun BlurVideoScreen(lifecycleOwner: androidx.lifecycle.LifecycleOwner) {
    val context = LocalContext.current
    var processedFrames by remember { mutableIntStateOf(0) }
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
                    "LIVE PORTRAIT · PHASE 1",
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
                        onSegmentationFrame = { processedFrames++ }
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
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(Color(0xFF56D69A)))
                    Spacer(Modifier.size(8.dp))
                    Text("Person segmentation: ${if (processedFrames > 0) "running" else "starting"}", color = Color.White)
                }
                Text(
                    "Processed frames: $processedFrames. This phase verifies the main rear camera and live person-mask detection. " +
                        "Background blur and video recording are the next pipeline stages.",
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
    onSegmentationFrame: () -> Unit
) {
    val context = LocalContext.current
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    val analyzer = remember { PersonSegmentationAnalyzer(onSegmentationFrame) }

    DisposableEffect(lifecycleOwner, previewView, analyzer) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        val executor = context.mainExecutor
        var cameraProvider: ProcessCameraProvider? = null

        val listener = Runnable {
            val provider = cameraProviderFuture.get()
            cameraProvider = provider
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { it.setAnalyzer(ExecutorsHolder.analysisExecutor, analyzer) }

            try {
                provider.unbindAll()
                // CameraX's default back selector uses the device's primary rear camera;
                // no zoom is applied, so the preview starts at the native 1× view.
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
        cameraProviderFuture.addListener(listener, executor)

        onDispose {
            cameraProvider?.unbindAll()
            analyzer.close()
        }
    }

    AndroidView(factory = { previewView }, modifier = modifier)
}

private object ExecutorsHolder {
    val analysisExecutor = Executors.newSingleThreadExecutor()
}

private class PersonSegmentationAnalyzer(
    private val onFrame: () -> Unit
) : ImageAnalysis.Analyzer {
    private val options = SelfieSegmenterOptions.Builder()
        .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
        .build()
    private val segmenter = Segmentation.getClient(options)
    private val isProcessing = AtomicBoolean(false)

    override fun analyze(imageProxy: androidx.camera.core.ImageProxy) {
        val mediaImage = imageProxy.image
        if (mediaImage == null || !isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        val input = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)
        segmenter.process(input)
            .addOnSuccessListener { mask ->
                // Accessing the mask buffer confirms that segmentation produced a frame mask.
                // The GL compositor will consume this mask in the blur-rendering phase.
                mask.buffer
                onFrame()
            }
            .addOnFailureListener { error ->
                android.util.Log.w("BlurVideo", "Person segmentation failed", error)
            }
            .addOnCompleteListener {
                isProcessing.set(false)
                imageProxy.close()
            }
    }

    fun close() {
        segmenter.close()
    }
}
