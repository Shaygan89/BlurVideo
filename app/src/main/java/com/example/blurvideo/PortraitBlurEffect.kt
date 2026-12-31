package com.example.blurvideo

import android.util.Log
import androidx.camera.core.CameraEffect
import androidx.camera.core.SurfaceProcessor
import java.util.concurrent.Executor

/**
 * Applies the GPU compositor to CameraX preview and, only while recording,
 * the video encoder output.
 */
class PortraitBlurEffect(
    targets: Int,
    executor: Executor,
    processor: SurfaceProcessor,
    onError: (Throwable) -> Unit = {}
) : CameraEffect(
    targets,
    executor,
    processor,
    { error ->
        Log.e("PortraitBlurEffect", "Camera effect failed", error)
        onError(error)
    }
)
