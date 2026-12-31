package com.example.blurvideo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.android.gms.tflite.client.TfLiteInitializationOptions
import com.google.android.gms.tflite.gpu.support.TfLiteGpu
import com.google.android.gms.tflite.java.TfLite
import org.tensorflow.lite.InterpreterApi
import org.tensorflow.lite.InterpreterApi.Options.TfLiteRuntime
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Arrays
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * MiDaS v2.1 Small inverse-depth estimation with LiteRT GPU.
 * Near surfaces produce brighter values; distant surfaces produce darker values.
 * The resulting ordering is relative and is not a measurement in metres.
 */
class MiDaSDepthEstimator(
    context: Context,
    private val onStatus: (String) -> Unit,
    private val onDepth: (ByteArray?, Int, Int) -> Unit
) {
    private val appContext = context.applicationContext
    private val worker = Executors.newSingleThreadExecutor()
    private val downloader = Executors.newSingleThreadExecutor()
    private val closed = AtomicBoolean(false)
    private val busy = AtomicBoolean(false)
    private val runtime = AtomicReference<RuntimeState?>(null)
    private var previousDepthMap: ByteArray? = null
    private var previousDepthWidth = 0
    private var previousDepthHeight = 0

    private data class RuntimeState(
        val interpreter: InterpreterApi,
        val inputBuffer: ByteBuffer,
        val outputBuffer: ByteBuffer,
        val outputElements: Int,
        val accelerator: String
    )

    private data class PreparedFrame(
        val input: FloatArray,
        val sourceWidth: Int,
        val sourceHeight: Int,
        val mask: ByteArray,
        val maskWidth: Int,
        val maskHeight: Int,
        val contentLeft: Int,
        val contentTop: Int,
        val contentWidth: Int,
        val contentHeight: Int
    )

    init {
        onStatus("Downloading MiDaS relative-depth model…")
        downloader.execute {
            val file = try {
                ensureModelFile()
            } catch (error: Exception) {
                Log.w(TAG, "MiDaS model download failed", error)
                if (!closed.get()) onStatus("Unavailable · using segmentation-only blur")
                null
            }
            if (file != null && !closed.get()) {
                runCatching { worker.execute { initialize(file) } }
            }
        }
    }

    fun submit(
        source: Bitmap,
        foregroundMask: ByteArray,
        maskWidth: Int,
        maskHeight: Int
    ): Boolean {
        if (closed.get() || runtime.get() == null || !busy.compareAndSet(false, true)) {
            return false
        }
        val frame = try {
            prepareFrame(source, foregroundMask, maskWidth, maskHeight)
        } catch (error: Exception) {
            busy.set(false)
            Log.w(TAG, "Could not prepare MiDaS input", error)
            return false
        }

        return try {
            worker.execute {
                try {
                    if (closed.get()) return@execute
                    val active = runtime.get() ?: return@execute
                    active.inputBuffer.clear()
                    for (value in frame.input) active.inputBuffer.putFloat(value)
                    active.inputBuffer.flip()
                    active.outputBuffer.clear()
                    active.interpreter.run(active.inputBuffer, active.outputBuffer)
                    active.outputBuffer.rewind()
                    val prediction = FloatArray(active.outputElements) {
                        active.outputBuffer.float
                    }
                    val depthMap = buildFarMap(prediction, frame)
                    if (!closed.get()) {
                        if (depthMap == null) {
                            previousDepthMap = null
                            previousDepthWidth = 0
                            previousDepthHeight = 0
                            onDepth(null, 0, 0)
                        } else {
                            val stableDepth = stabilizeDepthMap(
                                depthMap, frame.sourceWidth, frame.sourceHeight
                            )
                            onDepth(stableDepth, frame.sourceWidth, frame.sourceHeight)
                        }
                    }
                } catch (error: Exception) {
                    Log.e(TAG, "MiDaS inference failed; disabling depth model", error)
                    disableRuntime()
                    previousDepthMap = null
                    previousDepthWidth = 0
                    previousDepthHeight = 0
                    if (!closed.get()) {
                        onDepth(null, 0, 0)
                        onStatus("Unavailable · using segmentation-only blur")
                    }
                } finally {
                    busy.set(false)
                }
            }
            true
        } catch (error: Exception) {
            busy.set(false)
            Log.w(TAG, "MiDaS worker rejected a frame", error)
            false
        }
    }

    private fun initialize(file: File) {
        if (closed.get()) return
        var interpreter: InterpreterApi? = null
        try {
            val gpuAvailable = runCatching {
                Tasks.await(TfLiteGpu.isGpuDelegateAvailable(appContext))
            }.getOrDefault(false)

            val initializationOptions = TfLiteInitializationOptions.builder()
                .setEnableGpuDelegateSupport(gpuAvailable)
                .build()
            try {
                Tasks.await(TfLite.initialize(appContext, initializationOptions))
            } catch (gpuInitializationError: Exception) {
                if (!gpuAvailable) throw gpuInitializationError
                Log.w(TAG, "GPU runtime initialization failed; retrying default runtime", gpuInitializationError)
                Tasks.await(TfLite.initialize(appContext))
            }

            val modelBuffer = FileInputStream(file).channel.use { channel ->
                channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
            }

            var accelerator = "CPU"
            if (gpuAvailable) {
                try {
                    interpreter = createInterpreter(modelBuffer, useGpu = true)
                    accelerator = "GPU"
                } catch (gpuError: Exception) {
                    Log.w(TAG, "MiDaS GPU delegate failed; falling back to CPU", gpuError)
                }
            }
            if (interpreter == null) {
                interpreter = createInterpreter(modelBuffer, useGpu = false)
            }

            val activeInterpreter = interpreter
                ?: throw IllegalStateException("MiDaS interpreter was not created")
            val inputElements = activeInterpreter.getInputTensor(0).numElements()
            val outputElements = activeInterpreter.getOutputTensor(0).numElements()
            require(inputElements == INPUT_SIZE * INPUT_SIZE * 3) {
                "Unexpected MiDaS input tensor size: $inputElements"
            }
            require(outputElements >= OUTPUT_PIXELS) {
                "Unexpected MiDaS output tensor size: $outputElements"
            }

            val state = RuntimeState(
                interpreter = activeInterpreter,
                inputBuffer = ByteBuffer.allocateDirect(inputElements * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()),
                outputBuffer = ByteBuffer.allocateDirect(outputElements * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()),
                outputElements = outputElements,
                accelerator = accelerator
            )
            if (closed.get()) {
                activeInterpreter.close()
                return
            }
            runtime.set(state)
            onStatus("MiDaS active · $accelerator · relative depth")
            Log.i(TAG, "MiDaS Interpreter API initialized on $accelerator")
        } catch (error: Exception) {
            runCatching { interpreter?.close() }
            Log.e(TAG, "MiDaS initialization failed; using segmentation-only blur", error)
            if (!closed.get()) {
                onDepth(null, 0, 0)
                onStatus("Depth unavailable · using segmentation-only blur")
            }
        }
    }

    private fun createInterpreter(modelBuffer: ByteBuffer, useGpu: Boolean): InterpreterApi {
        modelBuffer.rewind()
        val options = InterpreterApi.Options()
            .setRuntime(TfLiteRuntime.FROM_SYSTEM_ONLY)
            .setNumThreads(4)
        if (useGpu) options.addDelegateFactory(GpuDelegateFactory())
        return InterpreterApi.create(modelBuffer, options)
    }

    private fun prepareFrame(
        source: Bitmap,
        foregroundMask: ByteArray,
        maskWidth: Int,
        maskHeight: Int
    ): PreparedFrame {
        require(maskWidth > 0 && maskHeight > 0)
        require(foregroundMask.size == maskWidth * maskHeight)

        // Keep the camera frame's aspect ratio and letterbox into the model's square input.
        val scale = min(INPUT_SIZE.toFloat() / source.width, INPUT_SIZE.toFloat() / source.height)
        val contentWidth = max(1, (source.width * scale).roundToInt())
        val contentHeight = max(1, (source.height * scale).roundToInt())
        val contentLeft = (INPUT_SIZE - contentWidth) / 2
        val contentTop = (INPUT_SIZE - contentHeight) / 2

        val scaled = Bitmap.createScaledBitmap(source, contentWidth, contentHeight, true)
        val inputBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(inputBitmap)
            // ImageNet mean padding is approximately zero after normalization.
            canvas.drawColor(Color.rgb(124, 116, 104))
            canvas.drawBitmap(
                scaled,
                contentLeft.toFloat(),
                contentTop.toFloat(),
                Paint(Paint.FILTER_BITMAP_FLAG)
            )
            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            inputBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            val input = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
            for (index in pixels.indices) {
                val color = pixels[index]
                val red = ((color shr 16) and 0xFF) / 255f
                val green = ((color shr 8) and 0xFF) / 255f
                val blue = (color and 0xFF) / 255f
                val offset = index * 3
                input[offset] = (red - 0.485f) / 0.229f
                input[offset + 1] = (green - 0.456f) / 0.224f
                input[offset + 2] = (blue - 0.406f) / 0.225f
            }
            return PreparedFrame(
                input = input,
                sourceWidth = source.width,
                sourceHeight = source.height,
                mask = foregroundMask.copyOf(),
                maskWidth = maskWidth,
                maskHeight = maskHeight,
                contentLeft = contentLeft,
                contentTop = contentTop,
                contentWidth = contentWidth,
                contentHeight = contentHeight
            )
        } finally {
            if (scaled !== source && !scaled.isRecycled) scaled.recycle()
            inputBitmap.recycle()
        }
    }

    private fun buildFarMap(prediction: FloatArray, frame: PreparedFrame): ByteArray? {
        require(prediction.size >= INPUT_SIZE * INPUT_SIZE) {
            "MiDaS output is smaller than the expected 256x256 map"
        }

        var minDepth = Float.POSITIVE_INFINITY
        var maxDepth = Float.NEGATIVE_INFINITY
        for (y in frame.contentTop until frame.contentTop + frame.contentHeight) {
            val row = y * INPUT_SIZE
            for (x in frame.contentLeft until frame.contentLeft + frame.contentWidth) {
                val value = prediction[row + x]
                if (value.isFinite()) {
                    minDepth = min(minDepth, value)
                    maxDepth = max(maxDepth, value)
                }
            }
        }
        val depthRange = maxDepth - minDepth
        if (!minDepth.isFinite() || !maxDepth.isFinite() || depthRange < 1e-6f) return null

        val scaleX = frame.contentWidth.toFloat() / frame.sourceWidth
        val scaleY = frame.contentHeight.toFloat() / frame.sourceHeight
        val subjectSamples = FloatArray(frame.contentWidth * frame.contentHeight)
        var subjectCount = 0
        for (y in frame.contentTop until frame.contentTop + frame.contentHeight) {
            val sourceY = (((y - frame.contentTop + 0.5f) / scaleY) - 0.5f)
                .roundToInt().coerceIn(0, frame.maskHeight - 1)
            for (x in frame.contentLeft until frame.contentLeft + frame.contentWidth) {
                val sourceX = (((x - frame.contentLeft + 0.5f) / scaleX) - 0.5f)
                    .roundToInt().coerceIn(0, frame.maskWidth - 1)
                val maskValue = frame.mask[sourceY * frame.maskWidth + sourceX].toInt() and 0xFF
                if (maskValue >= FOREGROUND_THRESHOLD) {
                    val raw = prediction[y * INPUT_SIZE + x]
                    if (raw.isFinite()) {
                        subjectSamples[subjectCount++] =
                            ((raw - minDepth) / depthRange).coerceIn(0f, 1f)
                    }
                }
            }
        }
        if (subjectCount < MIN_SUBJECT_SAMPLES) return null
        Arrays.sort(subjectSamples, 0, subjectCount)
        val subjectDepth = subjectSamples[subjectCount / 2]
        val farSpan = max(0.18f, subjectDepth - 0.02f)

        val farMap = ByteArray(INPUT_SIZE * INPUT_SIZE)
        for (y in frame.contentTop until frame.contentTop + frame.contentHeight) {
            val row = y * INPUT_SIZE
            val sourceY = (((y - frame.contentTop + 0.5f) / scaleY) - 0.5f)
                .roundToInt().coerceIn(0, frame.maskHeight - 1)
            for (x in frame.contentLeft until frame.contentLeft + frame.contentWidth) {
                val sourceX = (((x - frame.contentLeft + 0.5f) / scaleX) - 0.5f)
                    .roundToInt().coerceIn(0, frame.maskWidth - 1)
                val maskValue = frame.mask[sourceY * frame.maskWidth + sourceX].toInt() and 0xFF
                val inverseDepth = ((prediction[row + x] - minDepth) / depthRange)
                    .coerceIn(0f, 1f)
                val farDelta = subjectDepth - inverseDepth
                val amount = if (maskValue >= FOREGROUND_THRESHOLD) {
                    0f
                } else {
                    smoothstep(0.035f, farSpan, farDelta)
                }
                farMap[row + x] = (amount * 255f + 0.5f).toInt().coerceIn(0,255).toByte()
            }
        }

        // Upsample and un-letterbox to the original sensor aspect ratio.
        val output = ByteArray(frame.sourceWidth * frame.sourceHeight)
        for (y in 0 until frame.sourceHeight) {
            val modelY = frame.contentTop + (y + 0.5f) * scaleY - 0.5f
            val y0 = modelY.toInt().coerceIn(0, INPUT_SIZE - 1)
            val y1 = (y0 + 1).coerceAtMost(INPUT_SIZE - 1)
            val fy = (modelY - y0).coerceIn(0f, 1f)
            for (x in 0 until frame.sourceWidth) {
                val modelX = frame.contentLeft + (x + 0.5f) * scaleX - 0.5f
                val x0 = modelX.toInt().coerceIn(0, INPUT_SIZE - 1)
                val x1 = (x0 + 1).coerceAtMost(INPUT_SIZE - 1)
                val fx = (modelX - x0).coerceIn(0f, 1f)
                val p00 = farMap[y0 * INPUT_SIZE + x0].toInt() and 0xFF
                val p10 = farMap[y0 * INPUT_SIZE + x1].toInt() and 0xFF
                val p01 = farMap[y1 * INPUT_SIZE + x0].toInt() and 0xFF
                val p11 = farMap[y1 * INPUT_SIZE + x1].toInt() and 0xFF
                val top = p00 + (p10 - p00) * fx
                val bottom = p01 + (p11 - p01) * fx
                output[y * frame.sourceWidth + x] =
                    (top + (bottom - top) * fy).toInt().coerceIn(0,255).toByte()
            }
        }
        return output
    }


    /**
     * MiDaS runs less often than the camera. A small temporal filter removes
     * depth shimmer between inferences while quickly accepting large changes
     * at moving edges, so the old silhouette does not trail behind the subject.
     */
    private fun stabilizeDepthMap(
        current: ByteArray,
        width: Int,
        height: Int
    ): ByteArray {
        val previous = previousDepthMap
        if (
            previous == null ||
            previous.size != current.size ||
            previousDepthWidth != width ||
            previousDepthHeight != height
        ) {
            previousDepthMap = current.copyOf()
            previousDepthWidth = width
            previousDepthHeight = height
            return current
        }

        val result = ByteArray(current.size)
        for (index in current.indices) {
            val newValue = current[index].toInt() and 0xFF
            val oldValue = previous[index].toInt() and 0xFF
            val delta = abs(newValue - oldValue)
            val response = if (delta > 72) 0.90f else 0.58f
            result[index] = (oldValue + (newValue - oldValue) * response)
                .toInt().coerceIn(0, 255).toByte()
        }
        previousDepthMap = result
        return result
    }

    private fun smoothstep(edge0: Float, edge1: Float, value: Float): Float {
        val range = max(1e-5f, edge1 - edge0)
        val t = ((value - edge0) / range).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun ensureModelFile(): File {
        val directory = File(appContext.filesDir, "vision-models")
        if (!directory.exists() && !directory.mkdirs()) {
            throw IllegalStateException("Could not create depth model directory")
        }
        val destination = File(directory, MODEL_FILENAME)
        if (destination.exists() && sha256(destination) == MODEL_SHA256) return destination
        if (destination.exists()) destination.delete()

        val temporary = File(directory, "$MODEL_FILENAME.download")
        val connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 90_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "BlurVideo/1.0 Android")
        }
        try {
            connection.connect()
            if (connection.responseCode !in 200..299) {
                throw IllegalStateException("MiDaS server returned HTTP " + connection.responseCode)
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
                throw SecurityException("MiDaS model SHA-256 mismatch")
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

    private fun disableRuntime() {
        runtime.getAndSet(null)?.interpreter?.let { interpreter ->
            runCatching { interpreter.close() }
        }
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        downloader.shutdownNow()
        runCatching { worker.execute { disableRuntime() } }
        worker.shutdown()
    }

    companion object {
        private const val TAG = "MiDaSDepthEstimator"
        private const val INPUT_SIZE = 256
        private const val OUTPUT_PIXELS = INPUT_SIZE * INPUT_SIZE
        private const val FOREGROUND_THRESHOLD = 150
        private const val MIN_SUBJECT_SAMPLES = 64
        private const val MODEL_FILENAME = "midas_small_256_fp16.tflite"
        private const val MODEL_URL =
            "https://huggingface.co/litert-community/MiDaS-small/resolve/main/midas_small_256_fp16.tflite"
        private const val MODEL_SHA256 =
            "bec9bce704789e504ec306196fcb0aabe90fd25c2b9d7db382339741950890ca"
    }
}
