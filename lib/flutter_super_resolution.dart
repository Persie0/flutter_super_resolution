import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'dart:math' as math;
import 'dart:ui';
import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';

/// Callback for tracking progress during upscaling
typedef ProgressCallback = void Function(double progress, String message);

class FlutterUpscaler {
  OrtSession? _session;
  final int tileSize;    // Tile size for processing
  final int overlap;     // Overlap between tiles to prevent seams

  FlutterUpscaler({
    this.tileSize = 128,  // Default tile size
    this.overlap = 8,     // Default overlap
  }) : assert(overlap < tileSize, 'Overlap must be smaller than tile size');

  /// Initialize the ONNX model from assets
  Future<void> initializeModel(String modelPath) async {
    final sessionOptions = OrtSessionOptions();
    try {
      await sessionOptions.appendDefaultProviders();
      OrtEnv.instance.init();

      // Optimize for mobile devices
      sessionOptions.setIntraOpNumThreads(2);
      sessionOptions.setInterOpNumThreads(2);
      sessionOptions.setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);

      final rawAssetFile = await rootBundle.load(modelPath);
      final bytes = rawAssetFile.buffer.asUint8List();
      _session = OrtSession.fromBuffer(bytes, sessionOptions);
    } catch (e) {
      throw Exception('Failed to initialize ONNX Runtime from assets: $e');
    } finally {
      sessionOptions.release();
    }
  }

  /// Initialize the ONNX model from a file on the device
  Future<void> initializeModelFromFile(String filePath) async {
    final sessionOptions = OrtSessionOptions();
    try {
      await sessionOptions.appendDefaultProviders();
      OrtEnv.instance.init();

      // Optimize for mobile devices
      sessionOptions.setIntraOpNumThreads(2);
      sessionOptions.setInterOpNumThreads(2);
      sessionOptions.setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);

      final file = File(filePath);
      final bytes = await file.readAsBytes();
      _session = OrtSession.fromBuffer(bytes, sessionOptions);
    } catch (e) {
      throw Exception('Failed to initialize ONNX Runtime from file: $e');
    } finally {
      sessionOptions.release();
    }
  }

  /// Upscale an image with the specified scale factor
  Future<ui.Image?> upscaleImage(
      ui.Image sourceImage,
      int scale, {
        bool useTiling = true,
        ProgressCallback? onProgress,
      }) async {
    if (_session == null) {
      throw Exception('Model not initialized. Call initializeModel first.');
    }

    try {
      if (!useTiling || (sourceImage.width <= tileSize && sourceImage.height <= tileSize)) {
        return await _processFullImage(sourceImage, scale, onProgress);
      } else {
        return await _processByTiles(sourceImage, scale, onProgress);
      }
    } catch (e) {
      throw Exception('Error processing image: $e');
    }
  }

  Future<ui.Image> _processFullImage(
      ui.Image sourceImage,
      int scale,
      ProgressCallback? onProgress,
      ) async {
    const int totalSteps = 4;
    int currentStep = 0;

    void updateProgress(String stage) {
      currentStep++;
      final progress = currentStep / totalSteps;
      onProgress?.call(
        progress,
        'Processing full image: $stage (${(progress * 100).toStringAsFixed(1)}%)',
      );
    }

    // Step 1: Prepare input
    updateProgress('Preparing input');
    final inputTensor = await _prepareInputTensor(
      sourceImage,
      sourceImage.width,
      sourceImage.height,
    );

    // Step 2: Run inference
    updateProgress('Running neural network');
    List<dynamic> outputs;
    try {
      outputs = await _runInference(inputTensor);
    } finally {
      inputTensor.release();
    }

    // Step 3: Process output
    updateProgress('Processing output');
    final result = await _tensorToImage(
      outputs,
      (sourceImage.width * scale).toInt(),
      (sourceImage.height * scale).toInt(),
    );

    // Step 4: Finalizing
    updateProgress('Finalizing');

    return result;
  }

  Future<ui.Image> _processByTiles(
      ui.Image sourceImage,
      int scale,
      ProgressCallback? onProgress,
      ) async {
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    final paint = Paint();

    final numTilesX = (sourceImage.width / (tileSize - overlap)).ceil();
    final numTilesY = (sourceImage.height / (tileSize - overlap)).ceil();
    final totalTiles = numTilesX * numTilesY;
    int processedTiles = 0;

    // Calculate total steps for progress tracking
    const int stepsPerTile = 4; // Extract, prepare, process, draw
    final stepsCount = totalTiles * stepsPerTile;
    int currentStep = 0;

    void updateProgress(String stage) {
      currentStep++;
      final progress = currentStep / stepsCount;
      onProgress?.call(
        progress,
        'Tile ${processedTiles + 1}/$totalTiles: $stage (${(progress * 100).toStringAsFixed(1)}%)',
      );
    }

    for (int y = 0; y < numTilesY; y++) {
      for (int x = 0; x < numTilesX; x++) {
        // Calculate tile coordinates
        final tileX = x * (tileSize - overlap);
        final tileY = y * (tileSize - overlap);
        final tileWidth = math.min(tileSize, sourceImage.width - tileX);
        final tileHeight = math.min(tileSize, sourceImage.height - tileY);

        // Step 1: Extract tile
        updateProgress('Extracting tile');
        final tile = await _extractTile(
          sourceImage,
          tileX,
          tileY,
          tileWidth,
          tileHeight,
        );

        // Step 2: Prepare tensor
        updateProgress('Preparing tensor');
        final inputTensor = await _prepareInputTensor(
          tile,
          tileWidth,
          tileHeight,
        );

        // Step 3: Process tile
        updateProgress('Processing');
        List<dynamic> outputs;
        try {
          outputs = await _runInference(inputTensor);
        } finally {
          inputTensor.release();
        }

        final processedTile = await _tensorToImage(
          outputs,
          (tileWidth * scale).toInt(),
          (tileHeight * scale).toInt(),
        );

        // Step 4: Draw tile
        updateProgress('Drawing tile');
        final outputX = tileX * scale;
        final outputY = tileY * scale;
        canvas.drawImage(
          processedTile,
          Offset(outputX.toDouble(), outputY.toDouble()),
          paint,
        );

        processedTiles++;
      }
    }

    // Final progress update
    onProgress?.call(1.0, 'Finalizing image...');

    final finalWidth = sourceImage.width * scale;
    final finalHeight = sourceImage.height * scale;
    final picture = recorder.endRecording();
    return await picture.toImage(finalWidth, finalHeight);
  }

  Future<ui.Image> _extractTile(
      ui.Image source,
      int x,
      int y,
      int width,
      int height,
      ) async {
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);

    canvas.drawImageRect(
      source,
      Rect.fromLTWH(x.toDouble(), y.toDouble(), width.toDouble(), height.toDouble()),
      Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()),
      Paint(),
    );

    return await recorder.endRecording().toImage(width, height);
  }

  Future<OrtValueTensor> _prepareInputTensor(ui.Image image, int width, int height) async {
    final bytes = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    if (bytes == null) throw Exception('Failed to get image bytes');

    final rgbaList = bytes.buffer.asUint8List();
    final inputData = Float32List(3 * width * height);

    // Pre-calculate division for faster performance
    final inv255 = 1.0 / 255.0;
    final numPixels = width * height;
    final rOffset = 0 * numPixels;
    final gOffset = 1 * numPixels;
    final bOffset = 2 * numPixels;

    for (int i = 0; i < numPixels; i++) {
      final pixelIndex = i * 4;
      inputData[rOffset + i] = rgbaList[pixelIndex] * inv255;
      inputData[gOffset + i] = rgbaList[pixelIndex + 1] * inv255;
      inputData[bOffset + i] = rgbaList[pixelIndex + 2] * inv255;
    }

    return OrtValueTensor.createTensorWithDataList(
      inputData,
      [1, 3, height, width],
    );
  }

  Future<List<dynamic>> _runInference(OrtValueTensor inputTensor) async {
    final runOptions = OrtRunOptions();
    try {
      final outputs = await _session!.runAsync(runOptions, {'input': inputTensor});
      try {
        if (outputs == null || outputs.isEmpty || outputs[0] == null) {
          throw StateError('Model inference returned no valid outputs.');
        }
        final result = outputs[0]!.value as List<dynamic>;
        return result;
      } finally {
        if (outputs != null) {
          for (final output in outputs) {
            output?.release();
          }
        }
      }
    } finally {
      runOptions.release();
    }
  }

  Future<ui.Image> _tensorToImage(
      List<dynamic> outputs,
      int finalWidth,
      int finalHeight,
      ) async {
    final pixels = Uint8List(finalWidth * finalHeight * 4);
    int index = 0;

    // Explicit casting to strongly typed lists to avoid expensive dynamic resolution in the inner loops
    final batchOutput = outputs[0] as List;
    final rChannel = batchOutput[0] as List;
    final gChannel = batchOutput[1] as List;
    final bChannel = batchOutput[2] as List;

    for (int y = 0; y < finalHeight; y++) {
      final rRow = rChannel[y] as List;
      final gRow = gChannel[y] as List;
      final bRow = bChannel[y] as List;
      for (int x = 0; x < finalWidth; x++) {
        pixels[index++] = ((rRow[x] as double) * 255).clamp(0, 255).toInt();
        pixels[index++] = ((gRow[x] as double) * 255).clamp(0, 255).toInt();
        pixels[index++] = ((bRow[x] as double) * 255).clamp(0, 255).toInt();
        pixels[index++] = 255;
      }
    }

    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(
      pixels,
      finalWidth,
      finalHeight,
      ui.PixelFormat.rgba8888,
      completer.complete,
    );
    return completer.future;
  }

  /// Dispose of the upscaler and free resources
  void dispose() {
    _session?.release();
    _session = null;
  }
}
