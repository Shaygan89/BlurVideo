package com.example.blurvideo

import android.annotation.SuppressLint
import android.util.Log
import androidx.camera.core.CameraEffect
import androidx.camera.core.SurfaceProcessor
import java.util.concurrent.Executor

/**
 * Applies the GPU compositor to both CameraX preview and video output.
 * This is what makes the saved recording contain the same blur as the
 * live preview instead of recording the untouched camera stream.
 */
@SuppressLint("RestrictedApi")
class PortraitBlurEffect(
    targets: Int,
    executor: Executor,
    processor: SurfaceProcessor
) : CameraEffect(
    targets,
    TRANSFORMATION_CAMERA_AND_SURFACE_ROTATION,
    executor,
    processor,
    { error -> Log.e("PortraitBlurEffect", "Camera effect failed", error) }
)
