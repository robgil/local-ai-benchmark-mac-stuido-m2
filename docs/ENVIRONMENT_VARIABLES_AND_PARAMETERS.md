# Ollama Environment Variables and Parameters Documentation

## Server-side Environment Variables

These environment variables should be set once on your machine and affect every model that runs on that system:

### OLLAMA_FLASH_ATTENTION=1
Enables the experimental flash attention feature. Flash attention can significantly improve performance for certain models, particularly those with larger context windows.

### OLLAMA_KV_CACHE_TYPE=q8_0
Sets the quantization type for the Key/Value cache. This parameter controls how much memory is used for caching intermediate results during model inference. The `q8_0` setting uses 8-bit quantization, which reduces memory usage while maintaining good performance for most use cases.

### OLLAMA_KEEP_ALIVE=-1
Controls how long models stay loaded in memory. Setting to `-1` means models will remain loaded indefinitely until manually unloaded or Ollama is restarted. This setting is optimized for development workflows where you want to avoid repeatedly loading models.

### OLLAMA_MAX_LOADED_MODELS=2
Sets the maximum number of models that can be loaded simultaneously. This is important for memory management on systems with limited RAM. The value `2` allows for running two models at the same time while keeping memory usage within acceptable limits.

### OLLAMA_NUM_PARALLEL=1
Controls the maximum number of parallel requests that can be processed. Setting to `1` ensures that only one model request is processed at a time, which can help with memory usage and avoiding resource contention on systems with limited RAM.

## Model Parameters in Modelfiles

Each model configuration in the modelfiles uses specific parameters optimized for different model sizes and use cases:

### num_ctx
Sets the context length for the model. This is the number of tokens the model can consider when generating responses. Larger values (like 65536) allow for handling longer prompts or documents but consume more memory.

### num_batch
Controls the batch size for processing. This affects how many tokens are processed together in parallel. Smaller batch sizes use less memory but may be slower.

### num_thread
Sets the number of CPU threads to use for inference. On M2 Max systems with 12 cores (8P + 4E), setting this to 8 maximizes CPU utilization.

### num_predict
Determines the maximum number of tokens to generate in a single response. This helps control response length and resource usage.

### temperature
Controls the randomness of the output. Values closer to 0 produce more deterministic outputs, while higher values (like 1) produce more creative variation.

### top_p
Also known as nucleus sampling. This parameter controls how much of the probability mass to consider for sampling. Lower values (like 0.8) make outputs more focused.

### top_k
Controls how many of the highest probability tokens to consider for sampling. This helps limit the options and avoid very unlikely predictions.

### repeat_penalty
Penalizes repeated tokens in generation. Values greater than 1 discourage repetition, while values near 1 allow more natural repetition.

### min_p
Sets the minimum probability threshold for token selection. This can help prevent very low probability tokens from being selected.

### presence_penalty
Penalizes tokens that are already present in the input. This encourages the model to explore new topics rather than simply repeating what it has seen.

## Model-Specific Optimizations

The different model configurations in the README are optimized for their respective use cases:
- **qwen3-4b**: Smaller model optimized for speed and memory efficiency
- **qwen3-8b**: Balanced model for general coding tasks
- **qwen3-coder-30b**: Code-focused model with 64K context for handling complete files
- **qwen3.6-27b**: Enhanced model with better tool calling capabilities
- **qwen3.6-latest**: Latest iteration of qwen3.6 model
- **deepseek-r1-32b**: Math and algorithmic problem-solving focused model
