package com.example.blurvideo

import android.util.Log
import androidx.camera.core.CameraEffect
import androidx.camera.core.SurfaceProcessor
import java.util.concurrent.Executor

/**
 * Applies the GPU compositor to both CameraX preview and video output.
 * This makes the saved MP4 contain the same blur as the live preview.
 *
 * SurfaceOutput.updateTransformMatrix() is used per output, so CameraX's
 * crop and rotation transforms are respected independently for preview
 * and for the video encoder.
 */
class PortraitBlurEffect(
    targets: Int,
    executor: Executor,
    processor: SurfaceProcessor
) : CameraEffect(
    targets,
    executor,
    processor
) {
    init {
        // CameraX routes unrecoverable processor failures to this listener.
        // The SurfaceProcessor logs frame-level GL failures itself.
    }
}
