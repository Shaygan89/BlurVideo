package com.example.blurvideo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetectorResult
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

data class DetectedObjectBox(
    val bounds: RectF,
    val label: String,
    val score: Float
)

class MediaPipeObjectDetector(
    context: Context,
    private val inferenceExecutor: ExecutorService,
    private val onStatus: (String) -> Unit
) {
    private val appContext = context.applicationContext
    private val downloadExecutor = Executors.newSingleThreadExecutor()
    private val closed = AtomicBoolean(false)
    private val busy = AtomicBoolean(false)
    private val detector = AtomicReference<ObjectDetector?>(null)
    private val pending = AtomicReference<PendingFrame?>(null)
    private val timestamps = AtomicLong(0L)

    private data class PendingFrame(
        val bitmap: Bitmap,
        val image: MPImage,
        val callback: (List<DetectedObjectBox>?) -> Unit
    )

    init {
        onStatus("Downloading EfficientDet-Lite0 object model…")
        downloadExecutor.execute {
            val file = try {
                ensureModelFile()
            } catch (error: Exception) {
                Log.w(TAG, "EfficientDet model download failed", error)
                if (!closed.get()) onStatus("Object model unavailable · ML Kit fallback")
                null
            }
            if (file != null && !closed.get()) {
                try {
                    inferenceExecutor.execute { initialize(file) }
                } catch (error: Exception) {
                    Log.w(TAG, "Object detector executor was closed", error)
                }
            }
        }
    }

    fun submit(
        sourceBitmap: Bitmap,
        rotationDegrees: Int,
        onResults: (List<DetectedObjectBox>?) -> Unit
    ): Boolean {
        if (closed.get() || detector.get() == null) return false
        if (!busy.compareAndSet(false, true)) {
            onResults(null)
            return true
        }
        val upright = try {
            makeUprightCopy(sourceBitmap, rotationDegrees)
        } catch (error: Exception) {
            busy.set(false)
            Log.w(TAG, "Could not prepare EfficientDet input", error)
            return false
        }

        return try {
            inferenceExecutor.execute {
                if (closed.get() || detector.get() == null) {
                    if (!upright.isRecycled) upright.recycle()
                    busy.set(false)
                    onResults(emptyList())
                    return@execute
                }
                val mpImage = try {
                    BitmapImageBuilder(upright).build()
                } catch (error: Exception) {
                    Log.w(TAG, "Could not create EfficientDet MPImage", error)
                    if (!upright.isRecycled) upright.recycle()
                    busy.set(false)
                    onResults(emptyList())
                    return@execute
                }
                val frame = PendingFrame(upright, mpImage, onResults)
                if (!pending.compareAndSet(null, frame)) {
                    release(frame)
                    busy.set(false)
                    onResults(emptyList())
                    return@execute
                }
                val timestamp = timestamps.updateAndGet { old ->
                    maxOf(SystemClock.uptimeMillis(), old + 1L)
                }
                try {
                    detector.get()?.detectAsync(mpImage, timestamp)
                        ?: throw IllegalStateException("Object detector is no longer available")
                } catch (error: Exception) {
                    Log.w(TAG, "EfficientDet rejected a frame", error)
                    if (pending.compareAndSet(frame, null)) {
                        try { frame.callback(emptyList()) } finally { release(frame) }
                    }
                    busy.set(false)
                    disableDetector()
                    onStatus("Object model stopped · ML Kit fallback")
                }
            }
            true
        } catch (error: Exception) {
            if (!upright.isRecycled) upright.recycle()
            busy.set(false)
            Log.w(TAG, "EfficientDet executor rejected a frame", error)
            false
        }
    }

    private fun initialize(file: File) {
        if (closed.get()) return
        try {
            val base = BaseOptions.builder()
                .setModelAssetPath(file.absolutePath)
                .setDelegate(Delegate.CPU)
                .build()
            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(base)
                .setScoreThreshold(SCORE_THRESHOLD)
                .setMaxResults(MAX_RESULTS)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setResultListener { result, input -> handleResult(result, input) }
                .setErrorListener { error -> handleError(error) }
                .build()
            val created = ObjectDetector.createFromOptions(appContext, options)
            if (closed.get()) {
                created.close()
                return
            }
            detector.set(created)
            onStatus("EfficientDet-Lite0 · 80 classes · CPU")
            Log.i(TAG, "EfficientDet-Lite0 int8 live detector initialized")
        } catch (error: Exception) {
            Log.w(TAG, "EfficientDet initialization failed; ML Kit fallback stays active", error)
            if (!closed.get()) onStatus("Object model unavailable · ML Kit fallback")
        }
    }

    private fun handleResult(result: ObjectDetectorResult, input: MPImage) {
        val frame = pending.getAndSet(null)
        if (frame == null) {
            runCatching { input.close() }
            return
        }
        try {
            val items = result.detections().mapNotNull { detection ->
                val category = detection.categories().maxByOrNull { it.score() }
                    ?: return@mapNotNull null
                val bounds = detection.boundingBox()
                DetectedObjectBox(
                    RectF(bounds),
                    category.categoryName().takeIf { it.isNotBlank() } ?: "Object",
                    category.score().coerceIn(0f, 1f)
                )
            }.sortedByDescending { it.score }
            frame.callback(items)
        } catch (error: Exception) {
            Log.w(TAG, "Could not parse EfficientDet results", error)
            frame.callback(emptyList())
        } finally {
            if (input !== frame.image) runCatching { input.close() }
            release(frame)
            busy.set(false)
        }
    }

    private fun handleError(error: RuntimeException) {
        Log.w(TAG, "EfficientDet live-stream error", error)
        val frame = pending.getAndSet(null)
        if (frame != null) {
            try { frame.callback(emptyList()) } finally { release(frame) }
        }
        busy.set(false)
        disableDetector()
        onStatus("Object model error · ML Kit fallback")
    }

    private fun release(frame: PendingFrame) {
        runCatching { frame.image.close() }
        if (!frame.bitmap.isRecycled) frame.bitmap.recycle()
    }

    private fun makeUprightCopy(source: Bitmap, degrees: Int): Bitmap {
        val rotation = ((degrees % 360) + 360) % 360
        if (rotation == 0) {
            return source.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw IllegalStateException("Bitmap copy failed")
        }
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun ensureModelFile(): File {
        val directory = File(appContext.filesDir, "vision-models")
        if (!directory.exists() && !directory.mkdirs()) {
            throw IllegalStateException("Could not create detector model directory")
        }
        val destination = File(directory, MODEL_FILENAME)
        if (destination.exists() && sha256(destination) == MODEL_SHA256) return destination
        if (destination.exists()) destination.delete()
        val temporary = File(directory, "$MODEL_FILENAME.download")
        val connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 60_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "BlurVideo/1.0 Android")
        }
        try {
            connection.connect()
            if (connection.responseCode !in 200..299) {
                throw IllegalStateException("HTTP " + connection.responseCode)
            }
            val digest = MessageDigest.getInstance("SHA-256")
            BufferedInputStream(connection.inputStream).use { input ->
                BufferedOutputStream(FileOutputStream(temporary)).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                    }
                    output.flush()
                }
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actual.equals(MODEL_SHA256, ignoreCase = true)) {
                throw SecurityException("EfficientDet SHA-256 mismatch")
            }
            if (!temporary.renameTo(destination)) {
                FileInputStream(temporary).use { input ->
                    FileOutputStream(destination).use { output -> input.copyTo(output) }
                }
                temporary.delete()
            }
            return destination
        } finally {
            connection.disconnect()
            if (temporary.exists()) temporary.delete()
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun disableDetector() {
        detector.getAndSet(null)?.let { runCatching { it.close() } }
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        downloadExecutor.shutdownNow()
        pending.getAndSet(null)?.let { frame ->
            try { frame.callback(emptyList()) } finally { release(frame) }
        }
        disableDetector()
    }

    companion object {
        private const val TAG = "MediaPipeObjectDetector"
        private const val MODEL_FILENAME = "efficientdet_lite0_int8.tflite"
        private const val MODEL_URL =
            "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite"
        private const val MODEL_SHA256 =
            "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb"
        private const val SCORE_THRESHOLD = 0.35f
        private const val MAX_RESULTS = 5
    }
}
