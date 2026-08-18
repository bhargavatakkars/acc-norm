# **Architecture and Implementation of an Offline, High-Fidelity English Accent Normalization System**

## **1\. Theoretical Foundation of Accent Normalization**

The globalization of digital communication has necessitated advanced technological interventions to bridge linguistic and phonetic divides. A persistent challenge within international corporate environments involves the processing of heavily accented, non-native (L2) English speech. When a speaker from a distinct linguistic background communicates in English, the resulting acoustic output often carries phonetic substitutions, altered prosody, and varying rhythmic structures that can impede intelligibility for standard (L1) English listeners1. Addressing this requires a robust accent normalization framework designed to convert L2-accented speech into highly intelligible, standard English speech while preserving the temporal flow of the original communication1.  
Traditional accent conversion methodologies attempt direct acoustic mapping, utilizing frame-to-frame conversion or flow-matching synthesizers to alter the Mel-spectrogram directly1. While theoretically elegant, these approaches are computationally prohibitive, requiring dedicated Graphics Processing Units (GPUs) and extensive training on parallel L1-L2 datasets1. Furthermore, direct acoustic manipulation often introduces robotic artifacts, violating the requirement for a natural, human-like voice. To satisfy the strict hardware constraints of an Intel i5 processor with 16GB of RAM and no dedicated GPU, a decoupled pipeline is required. This pipeline relies on a cascading architecture: Automatic Speech Recognition (ASR) to extract the semantic content, followed by Text-to-Speech (TTS) synthesis to regenerate the audio in a clear, unaccented voice. This approach not only ensures computational feasibility on CPU architectures but also guarantees pristine acoustic quality free from the artifacts of direct waveform manipulation.

## **2\. Environmental Constraints and Asset Procurement**

Deploying advanced machine learning architectures within secure organizational networks presents a significant logistical hurdle. Standard model repositories, such as Hugging Face, are frequently blocked by corporate firewalls, preventing the automated downloading of model weights and tokenizers via standard application programming interfaces (APIs). However, the network environment permits downloads from GitHub, enabling the procurement of raw, open-source models and standalone binaries.  
To construct the accent normalization system, all dependencies and model weights must be sourced directly from GitHub releases and executed locally. This requires an entirely offline architecture that does not rely on cloud-based inference APIs or dynamic package resolution during runtime.

| Component | Function | GitHub Procurement Source | Required Assets |
| :---- | :---- | :---- | :---- |
| **FFmpeg** | Media demultiplexing and encoding | BtbN/FFmpeg-Builds | Static win64 or linux64 archive3 |
| **ASR Engine** | Speech-to-Text transcription | SYSTRAN/faster-whisper | CTranslate2 .bin and vocabulary.txt files5 |
| **TTS Engine** | High-fidelity voice synthesis | thewh1teagle/kokoro-onnx | kokoro-v1.0.onnx and voices-v1.0.bin \[cite: 7, 8\] |
| **Phonemizer** | Text-to-phoneme conversion | espeak-ng/espeak-ng | Compiled system binaries or DLLs9 |

The FFmpeg suite, which serves as the foundational engine for all audio and video manipulation, is acquired as a static build from the BtbN repository, avoiding the need for complex system-level package managers3. The user extracts the archive and appends the bin directory to the host operating system's environment variables, making the executable globally available to the Python subprocesses3. Similarly, the ONNX-compiled weights for the Kokoro TTS engine and the CTranslate2 weights for Faster-Whisper are downloaded directly from their respective repository release pages, ensuring the system remains entirely self-contained8.

## **3\. Pipeline Architecture and Hardware Utilization**

Operating multiple neural networks on an Intel i5 processor with 16GB of RAM necessitates strict memory management and sequential processing. Attempting to load an ASR model, a web server, a video processing array, and a TTS model simultaneously will invariably lead to Out-Of-Memory (OOM) exceptions or aggressive disk swapping, which degrades performance to a halt.  
The system architecture is designed as a linear state machine. The memory allocation is carefully orchestrated so that only one heavily parameterized model resides in Random Access Memory (RAM) at any given time. The pipeline operates in discrete stages: first, the video is ingested and the audio is extracted; second, the ASR model is loaded into memory, processes the entire audio track, and is subsequently purged using Python's garbage collection mechanisms. Third, the system yields entirely to a lightweight web interface for human validation. Finally, upon validation, the TTS model is loaded into memory to synthesize the audio, followed by the final video compositing phase. This sequential orchestration guarantees that the 16GB RAM constraint is never breached, while fully utilizing the multi-threading capabilities of the i5 CPU.

## **4\. Media Demultiplexing and Pre-processing**

The initial phase of the accent normalization pipeline involves separating the audio track from the uploaded video file. The system utilizes MoviePy, a Python module that wraps FFmpeg commands, to perform this demultiplexing12. It is critical to utilize a stable, older version of the library, specifically version 1.0.3, as recent major version updates have introduced breaking changes to the namespace, entirely removing the moviepy.editor module and causing unpredictable behavior in audio compositing14.  
Upon receiving the video file, the system initializes a VideoFileClip object and isolates the audio track. To optimize the audio for the subsequent speech recognition phase, the track is exported as a 16,000 Hz, 16-bit mono WAV file.

Python  
from moviepy.editor import VideoFileClip

def extract\_normalized\_audio(video\_path, output\_audio\_path):  
    video\_clip \= VideoFileClip(video\_path)  
    audio\_clip \= video\_clip.audio  
    audio\_clip.write\_audiofile(  
        output\_audio\_path,   
        fps=16000,   
        nbytes=2,   
        codec='pcm\_s16le',  
        logger=None  
    )  
    audio\_clip.close()  
    video\_clip.close()

The sample rate of 16,000 Hz is the mathematical optimum for speech recognition models, including Whisper, ensuring that the neural network does not waste CPU cycles downsampling high-fidelity audio internally15. The explicit closure of the clip objects ensures that file handles are released, preventing memory leaks during batch processing16.

## **5\. Semantic Segmentation via Voice Activity Detection**

A core requirement of the system is to divide the video into manageable chunks (approximately 6 seconds in duration) to facilitate line-by-line review in the web interface. However, splitting audio at arbitrary, rigid 6-second intervals is acoustically destructive. An arbitrary cut will likely slice through the middle of a word or phoneme, causing the ASR engine to fail to transcribe the boundary words and creating a disjointed, jarring experience for the user reviewing the text.  
To resolve this, the architecture employs Voice Activity Detection (VAD) to perform semantic segmentation. By leveraging the Silero VAD model, which is highly optimized for CPU execution and natively integrated into the transcription pipeline, the system analyzes the audio waveform to identify precise moments of silence or non-speech10.  
The chunking algorithm calculates the optimal split points by accumulating speech segments until the total duration approaches the target of 6 seconds. Once the threshold is reached, the algorithm scans for the nearest silence boundary detected by the VAD and executes the split at that precise millisecond.

| Segment Index | Raw Duration | VAD Silence Boundary | Final Chunk Duration | Semantic Integrity |
| :---- | :---- | :---- | :---- | :---- |
| Chunk 1 | 0.0s \- 6.0s | 5.8s | 5.8s | Intact (Ends on pause) |
| Chunk 2 | 5.8s \- 11.8s | 12.1s | 6.3s | Intact (Extended to next pause) |
| Chunk 3 | 12.1s \- 18.1s | 17.5s | 5.4s | Intact (Cut early at pause) |

This dynamic segmentation ensures that each chunk represents a complete phrase or sentence. Consequently, when the user reviews the transcribed text in the user interface, they are presented with coherent, logically complete lines of English, drastically reducing the cognitive load required for validation and editing.

## **6\. Asynchronous Speech-to-Text Transcription on CPU**

Transcribing heavily accented English speech requires a robust ASR model. Given the hardware limitations of an Intel i5 processor without a GPU, standard PyTorch implementations of large models are prohibitively slow. The system circumvents this by utilizing faster-whisper, a reimplementation of OpenAI's Whisper architecture utilizing the CTranslate2 inference engine5.  
CTranslate2 is specifically engineered for Transformer models and provides up to a four-fold increase in inference speed compared to the standard implementation11. To maximize throughput on the i5 architecture, the model is initialized using INT8 quantization11. Quantization reduces the precision of the neural network weights from 32-bit floating-point numbers to 8-bit integers, effectively shrinking the memory footprint by 75% and leveraging the Advanced Vector Extensions (AVX2) instruction sets inherent in modern Intel processors.  
The configuration of the ASR engine requires precise tuning of the threading parameters to prevent the operating system from thrashing due to excessive context switching. The cpu\_threads parameter is explicitly mapped to the number of physical cores available on the processor, ensuring optimal parallelization without overloading the logical cores.

Python  
from faster\_whisper import WhisperModel

def transcribe\_audio\_chunks(audio\_path):  
    \# Initialize the model with INT8 quantization for CPU efficiency  
    model \= WhisperModel(  
        "base.en",   
        device="cpu",   
        compute\_type="int8",   
        cpu\_threads=4   
    )  
      
    \# Execute transcription with VAD filtering enabled  
    segments, info \= model.transcribe(  
        audio\_path,   
        vad\_filter=True,  
        vad\_parameters=dict(min\_silence\_duration\_ms=500)  
    )  
    return segments

The integration of the vad\_filter=True parameter commands the engine to bypass regions of ambient noise or silence, further accelerating the transcription process17. The output generated by this stage is a structured list of segments, containing the precise start time, end time, and transcribed text for each semantically segmented chunk, ready to be passed to the state management layer.

## **7\. Interactive Validation via Localhost Web Interface**

A central tenet of the system's design is the necessity for Human-in-the-Loop (HITL) validation. Accented speech, particularly when heavily influenced by varied L1 phonologies, can result in transcription errors even with robust ASR models. The application must pause automated processing and present the transcribed text to the user in a local web browser, allowing them to verify and edit the English sentences chunk by chunk before proceeding to the final voice synthesis.

### **7.1. Streamlit Architecture and State Management**

To construct this local web interface rapidly and reliably, the architecture utilizes Streamlit, an open-source Python framework designed for creating data-driven web applications18. Streamlit operates on a unique execution model where the entire Python script reruns from top to bottom upon every user interaction19. While this simplifies the development of reactive interfaces, it poses a severe risk of data loss; if a user edits a text box, the subsequent rerun could overwrite their edits by re-executing the transcription phase.  
To circumvent this, the system relies heavily on st.session\_state, a dictionary-like object that persists data across execution reruns19. Upon the initial transcription of the audio, the structured data (chunk ID, timestamps, and text) is injected into the session state.

### **7.2. The Data Editor and Audio Preview**

To satisfy the requirement of presenting the text line-by-line in approximately 6-second intervals, the UI employs the st.data\_editor widget21. This component renders an interactive, tabular interface where the user can directly manipulate the contents of the text column.  
The interface is structured to maximize usability. Because the user must determine if the transcription accurately reflects the speaker's original intent, they must be able to listen to the specific isolated chunk of accented audio. The system utilizes the st.audio component to render an HTML5 audio player directly alongside or below the data editor, allowing the user to click and hear the exact segment of speech corresponding to the text they are reviewing23.

| Segment | Start | End | Transcribed English Text (Editable) |
| :---- | :---- | :---- | :---- |
| 1 | 0.0s | 5.8s | The organizational structure was updated. |
| 2 | 5.8s | 12.1s | We need to focus on the new deliverables. |
| 3 | 12.1s | 17.5s | Please review the attached documents. |

Once the user is satisfied that the text in the data editor accurately reflects standard English, they initiate the synthesis phase by clicking an st.button23. This action locks the edited text within the session state, purges the ASR model from memory to free up RAM, and triggers the loading of the Text-to-Speech engine.

## **8\. High-Fidelity Neural Speech Synthesis**

To fulfill the explicit requirement that the output must possess a "humanly feeling" and "should not look like a robot voice," the system abandons legacy concatenative synthesis methods and basic parametric models. Instead, it deploys Kokoro, an ultra-lightweight, state-of-the-art neural TTS model based on the StyleTTS architecture24.

### **8.1. Kokoro-ONNX and CPU Optimization**

Kokoro achieves an exceptional Mean Opinion Score (MOS) for voice naturalness, rivaling models that are exponentially larger, despite containing only 82 million parameters24. This compact footprint is paramount for execution on an Intel i5 processor. To further optimize inference, the architecture utilizes the kokoro-onnx implementation, executing the model via the ONNX Runtime engine rather than PyTorch26.  
To ensure the ONNX Runtime operates efficiently on the i5 CPU without causing thermal throttling, the execution provider must be explicitly configured. By defining SessionOptions, the system sets intra\_op\_num\_threads to match the physical core count, enabling efficient parallelization within individual neural network operators27. Furthermore, setting the execution mode to ORT\_SEQUENTIAL ensures that the graph nodes are processed sequentially, which is optimal for models like Kokoro that lack heavy branching, thereby preventing thread contention27.

### **8.2. Offline Phonemization via Espeak-NG**

Neural TTS models do not process raw text; they require grapheme-to-phoneme (G2P) conversion to understand the phonetic pronunciation of words. Kokoro relies on espeak-ng as its underlying phonemization engine10. Because the organizational network blocks dynamic package downloads, relying on Python wrappers to fetch dependencies at runtime will fail.  
The system requires espeak-ng to be installed directly on the host operating system. The Python script then explicitly links to this local installation by defining the PHONEMIZER\_ESPEAK\_LIBRARY environment variable, pointing directly to the compiled shared object (.so) or dynamic link library (.dll) file9.

Python  
import os  
from kokoro\_onnx import Kokoro

\# Explicitly link the offline espeak-ng binary  
os.environ\["PHONEMIZER\_ESPEAK\_LIBRARY"\] \= "/usr/lib/x86\_64-linux-gnu/libespeak-ng.so"

\# Initialize the ONNX model with the downloaded weights and voice matrix  
kokoro \= Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

\# Synthesize a specific validated chunk  
samples, sample\_rate \= kokoro.create(  
    validated\_text,   
    voice="am\_adam",   
    speed=1.0,   
    lang="en-us"  
)

The model supports various voice profiles, allowing the user to select a persona (such as am\_adam for a mature American male voice) that best fits the context of the video8. The synthesis iteration loops through the validated text chunks, generating raw floating-point numpy arrays representing the high-fidelity audio waveform at a sample rate of 24,000 Hz.

## **9\. Temporal Alignment and Dynamic Rate Normalization**

The most mathematically rigorous requirement of the system involves synchronizing the newly synthesized standard English speech with the visual timing of the original video. The prompt stipulates that while visual lip-syncing is unnecessary, the timing must be matched. Critically, the prompt highlights a challenging edge case: "sometimes the guy in teh video might speak very very slow, our output should not e laggy, isnetad it could be optimized well to hear and undertand".  
This dictates a dual-threshold temporal alignment strategy. The system must adjust the duration of the synthesized speech to fit the original temporal window, but it must intelligently avoid stretching the audio so much that it becomes distorted, drawn-out, or "laggy."

### **9.1. The Phase Vocoder Algorithm**

When the duration of the synthesized audio closely matches the original audio, the system employs time-stretching. Modifying the playback speed of an audio file natively alters its pitch, resulting in an unnatural distortion31. To decouple duration from pitch, the architecture utilizes a Phase Vocoder algorithm implemented via the librosa library33.  
For a given chunk, the stretch rate is calculated as the ratio of the synthesized duration to the original duration:  
![][image1]  
The system applies librosa.effects.time\_stretch(y, rate=Rate)35. This algorithm executes a Short-Time Fourier Transform (STFT) to map the audio waveform into the frequency domain, scales the temporal axis, mathematically corrects the phase discontinuities across frames, and finally applies an Inverse STFT to reconstruct the time-domain waveform34. This operation ensures that a 4-second synthesized phrase can be perfectly stretched to fill a 5-second video window without altering the fundamental frequency (pitch) of the voice.

### **9.2. Dynamic Thresholding for Slow Speakers**

If the original speaker spoke exceedingly slowly, the target duration might be vastly larger than the natural synthesized duration (e.g., the original audio was 10 seconds, but the TTS engine synthesized the clear English text in 4 seconds). If the system attempts to stretch 4 seconds of audio into 10 seconds (a rate of 0.4), the resulting voice will sound lethargic, robotic, and severely laggy, directly violating the user's constraints.  
To prevent this, the architecture implements dynamic thresholding. If the calculated stretch rate falls below a predefined threshold (e.g., 0.75), the system abandons uniform time-stretching. Instead, it applies a minimal stretch to ensure the voice maintains a natural, intelligible pacing, and fills the remaining temporal void with digital silence (padding).  
By utilizing the pydub library, the system generates an AudioSegment.silent(duration=padding\_ms) object38. This silence is strategically appended to the end of the synthesized phrase. The visual result is that the speaker in the video finishes their thought visually while the new, briskly paced audio finishes concurrently, leaving a natural pause in the audio track that matches the remaining duration of the original chunk. This guarantees that the output remains highly optimized for auditory comprehension without inducing lag.

## **10\. Final Compositing and H.264 Export**

The final stage of the accent normalization pipeline involves concatenating the temporally aligned audio chunks and multiplexing them back into the original video file, completely replacing the accented audio track.

### **10.1. Audio Concatenation and Crossfading**

The individual audio chunks, now perfectly matched to their corresponding video segments in duration, must be merged into a single continuous track. The system utilizes pydub to append each segment sequentially39. To prevent acoustic artifacts—such as clicks or pops that occur when waveforms do not align perfectly at the zero-crossing—a microscopic crossfade is applied at the boundary of every chunk40.

Python  
from pydub import AudioSegment

final\_audio \= AudioSegment.empty()  
for chunk in aligned\_chunks:  
    \# Convert the processed numpy array back to an AudioSegment  
    segment \= AudioSegment(  
        chunk.tobytes(),   
        frame\_rate=24000,   
        sample\_width=4,   
        channels=1  
    )  
    \# Append with a 15-millisecond crossfade to smooth transitions  
    final\_audio \= final\_audio.append(segment, crossfade=15)

final\_audio.export("temp\_final\_audio.wav", format\="wav")

This operation yields a cohesive, artifact-free master audio track that mirrors the exact millisecond duration of the original video.

### **10.2. Video Multiplexing via MoviePy**

With the master audio track prepared, MoviePy is invoked to perform the final multiplexing. As noted previously, relying on the set\_audio() method alone can occasionally result in detached audio objects due to underlying object referencing issues42. The optimal approach is to wrap the audio track within a CompositeAudioClip12.  
The writing process must be explicitly defined to maximize compatibility and performance on the Intel i5 processor.

Python  
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip

\# Load the original video and the master TTS audio  
video\_clip \= VideoFileClip("original\_video.mp4")  
new\_audio\_clip \= AudioFileClip("temp\_final\_audio.wav")

\# Apply the composite audio to the video  
composite\_audio \= CompositeAudioClip(\[new\_audio\_clip\])  
final\_video \= video\_clip.set\_audio(composite\_audio)

\# Export the video using explicit, highly-compatible codecs  
final\_video.write\_videofile(  
    "normalized\_output.mp4",   
    codec="libx264",   
    audio\_codec="aac",   
    fps=video\_clip.fps,  
    threads=4,  
    preset="ultrafast"  
)

By forcing the video codec to libx264 and the audio codec to aac, the software circumvents any proprietary or unusual codecs that may have been present in the source video, ensuring the output file is universally playable across browsers and operating systems43. Furthermore, passing the threads=4 argument instructs the underlying FFmpeg subprocess to utilize the multiple physical cores of the i5 processor, significantly accelerating the rendering process. The preset="ultrafast" flag further reduces CPU load during encoding, satisfying the user's stipulation that while they can wait, processing should be reasonably optimized for their hardware.

## **11\. Conclusion**

The architectural design detailed in this report successfully navigates the complex intersection of organizational network restrictions, hardware limitations, and high-fidelity media processing. By orchestrating a decoupled pipeline, the system effectively normalizes heavily accented English speech into pristine, human-like audio using an Intel i5 processor without GPU acceleration.  
The strategic utilization of Faster-Whisper via CTranslate2 ensures efficient, accurate transcription, while the integration of Silero VAD guarantees semantic integrity during the segmentation process. The implementation of a localhost Streamlit interface satisfies the critical requirement for human-in-the-loop validation, empowering users to edit transcriptions via an intuitive data editor prior to synthesis. The deployment of the Kokoro-ONNX model, operating entirely offline via direct GitHub procurement, delivers unparalleled voice naturalness, circumventing the robotic artifacts typical of legacy text-to-speech systems. Finally, the application of dynamic thresholding alongside phase vocoder time-stretching resolves the complex temporal alignment constraints, ensuring that the synthesized speech seamlessly matches the original video timing without suffering from lag or distortion when processing slow speakers. This holistic, strictly offline framework provides a resilient, highly optimized solution for enterprise-grade speech normalization.

#### **Works cited**

> 1. \[2607.03928\] TokAN: Accent Normalization Using Self-Supervised Speech Tokens \- arXiv, [https://arxiv.org/abs/2607.03928](https://arxiv.org/abs/2607.03928)  
> 2. arXiv:2011.01678v2 \[eess.AS\] 17 Jun 2021, [https://arxiv.org/pdf/2011.01678](https://arxiv.org/pdf/2011.01678)  
> 3. How to Install FFmpeg on Windows? \- Soundbound, [https://soundbound.app/ffmpeg-windows/](https://soundbound.app/ffmpeg-windows/)  
> 4. Releases · BtbN/FFmpeg-Builds \- GitHub, [https://github.com/btbn/ffmpeg-builds/releases](https://github.com/btbn/ffmpeg-builds/releases)  
> 5. Faster Whisper transcription with CTranslate2 \- GitHub, [https://github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)  
> 6. Releases · SYSTRAN/faster-whisper \- GitHub, [https://github.com/SYSTRAN/faster-whisper/releases](https://github.com/SYSTRAN/faster-whisper/releases)  
> 7. kokoro-onnx/examples/save.py at main \- GitHub, [https://github.com/thewh1teagle/kokoro-onnx/blob/main/examples/save.py](https://github.com/thewh1teagle/kokoro-onnx/blob/main/examples/save.py)  
> 8. Releases · thewh1teagle/kokoro-onnx \- GitHub, [https://github.com/thewh1teagle/kokoro-onnx/releases](https://github.com/thewh1teagle/kokoro-onnx/releases)  
> 9. Included espeak library not compatible with Ubuntu 20.04 · Issue \#39 · thewh1teagle/kokoro-onnx \- GitHub, [https://github.com/thewh1teagle/kokoro-onnx/issues/39](https://github.com/thewh1teagle/kokoro-onnx/issues/39)  
> 10. shshalom/voicesmith-mcp: Local AI voice for coding assistants — TTS & STT via MCP. Kokoro ONNX \+ faster-whisper, fully offline. \- GitHub, [https://github.com/shshalom/voicesmith-mcp](https://github.com/shshalom/voicesmith-mcp)  
> 11. Faster Whisper transcription with CTranslate2 \- GitHub, [https://github.com/AIXerum/faster-whisper](https://github.com/AIXerum/faster-whisper)  
> 12. How to Add Audio to Video in Python, [https://thepythoncode.com/article/add-audio-to-video-in-python?ref=morioh.com](https://thepythoncode.com/article/add-audio-to-video-in-python?ref=morioh.com)  
> 13. moviepy \- PyPI, [https://pypi.org/project/moviepy/](https://pypi.org/project/moviepy/)  
> 14. ModuleNotFoundError while importing moviepy.editor \- Stack Overflow, [https://stackoverflow.com/questions/79284285/modulenotfounderror-while-importing-moviepy-editor](https://stackoverflow.com/questions/79284285/modulenotfounderror-while-importing-moviepy-editor)  
> 15. st.audio\_input \- Streamlit Docs, [https://docs.streamlit.io/develop/api-reference/widgets/st.audio\_input](https://docs.streamlit.io/develop/api-reference/widgets/st.audio_input)  
> 16. Extract MP4 Audio to MP3 with Python's MoviePy | Kite Metric, [https://kitemetric.com/blogs/effortlessly-extract-audio-from-mp4-videos-with-moviepy](https://kitemetric.com/blogs/effortlessly-extract-audio-from-mp4-videos-with-moviepy)  
> 17. Whisper.cpp vs faster-whisper 2026: STT Speed Test \- PromptQuorum, [https://www.promptquorum.com/power-local-llm/local-whisper-stt-comparison-2026](https://www.promptquorum.com/power-local-llm/local-whisper-stt-comparison-2026)  
> 18. Ultimate guide to the Streamlit library \- Deepnote, [https://deepnote.com/blog/ultimate-guide-to-the-streamlit-library](https://deepnote.com/blog/ultimate-guide-to-the-streamlit-library)  
> 19. Building a Video Editing App in Python: How to Create a UI with Streamlit (Part 1\) | Edlitera, [https://www.edlitera.com/blog/posts/user-interface-streamlit-python](https://www.edlitera.com/blog/posts/user-interface-streamlit-python)  
> 20. Building a Video Editing App in Python: How to Create a UI with Streamlit (Part 2\) | Edlitera, [https://www.edlitera.com/blog/posts/user-interface-streamlit-python-part2](https://www.edlitera.com/blog/posts/user-interface-streamlit-python-part2)  
> 21. st.column\_config.AudioColumn \- Streamlit Docs, [https://docs.streamlit.io/develop/api-reference/data/st.column\_config/st.column\_config.audiocolumn](https://docs.streamlit.io/develop/api-reference/data/st.column_config/st.column_config.audiocolumn)  
> 22. st.data\_editor \- Streamlit Docs, [https://docs.streamlit.io/develop/api-reference/data/st.data\_editor](https://docs.streamlit.io/develop/api-reference/data/st.data_editor)  
> 23. Streamlit Python: Tutorial \- DataCamp, [https://www.datacamp.com/tutorial/streamlit](https://www.datacamp.com/tutorial/streamlit)  
> 24. Kokoro TTS: Text to Speech AI Model Review (2026) | tasarim.ai, [https://tasarim.ai/en/models/kokoro-tts](https://tasarim.ai/en/models/kokoro-tts)  
> 25. Kokoro 82M vs Supertonic 3 vs Inflect-Nano-v1: CPU TTS Benchmark \- GitHub, [https://github.com/gauravvij/kokoro-tts-vs-supertonic-3-tts](https://github.com/gauravvij/kokoro-tts-vs-supertonic-3-tts)  
> 26. kokoro-onnx \- PyPI, [https://pypi.org/project/kokoro-onnx/](https://pypi.org/project/kokoro-onnx/)  
> 27. Thread management | onnxruntime, [https://onnxruntime.ai/docs/performance/tune-performance/threading.html](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)  
> 28. \[Performance\] Inference speed discrepancy between two r200 models on CPU · Issue \#15630 · microsoft/onnxruntime \- GitHub, [https://github.com/microsoft/onnxruntime/issues/15630](https://github.com/microsoft/onnxruntime/issues/15630)  
> 29. version 0.4.7 by misaki, works wrong. · Issue \#147 · thewh1teagle/kokoro-onnx \- GitHub, [https://github.com/thewh1teagle/kokoro-onnx/issues/147](https://github.com/thewh1teagle/kokoro-onnx/issues/147)  
> 30. Kokoro-TTS的C++移植(windows, linux, android) \- 智能体开发者社区, [https://adg.csdn.net/694d02505b9f5f31781acab8.html](https://adg.csdn.net/694d02505b9f5f31781acab8.html)  
> 31. A Comprehensive Guide to Audio Processing with Librosa in Python | by Rijul Dahiya, [https://medium.com/@rijuldahiya/a-comprehensive-guide-to-audio-processing-with-librosa-in-python-a49276387a4b](https://medium.com/@rijuldahiya/a-comprehensive-guide-to-audio-processing-with-librosa-in-python-a49276387a4b)  
> 32. How to change audio speed without changing pitch? \- Stack Overflow, [https://stackoverflow.com/questions/41397111/how-to-change-audio-speed-without-changing-pitch](https://stackoverflow.com/questions/41397111/how-to-change-audio-speed-without-changing-pitch)  
> 33. Hands-On Guide To Librosa For Handling Audio Files \- Analytics Vidhya, [https://www.analyticsvidhya.com/blog/2024/01/hands-on-guide-to-librosa-for-handling-audio-files/](https://www.analyticsvidhya.com/blog/2024/01/hands-on-guide-to-librosa-for-handling-audio-files/)  
> 34. librosa.effects.pitch\_shift — librosa 0.11.0 documentation, [https://librosa.org/doc/0.11.0/generated/librosa.effects.pitch\_shift.html](https://librosa.org/doc/0.11.0/generated/librosa.effects.pitch_shift.html)  
> 35. Tutorial — librosa 0.11.0 documentation, [https://librosa.org/doc/0.11.0/tutorial.html](https://librosa.org/doc/0.11.0/tutorial.html)  
> 36. Data Augmentation Techniques for Audio Data in Python \- Leonie Monigatti, [https://www.leoniemonigatti.com/blog/data-augmentation-techniques-for-audio-data.html](https://www.leoniemonigatti.com/blog/data-augmentation-techniques-for-audio-data.html)  
> 37. “Transforming Sound: Audio Augmentation in Python” | by Prerak Joshi | Medium, [https://medium.com/@joshiprerak123/transforming-sound-audio-augmentation-in-python-89c1c08a836b](https://medium.com/@joshiprerak123/transforming-sound-audio-augmentation-in-python-89c1c08a836b)  
> 38. AudioSegment/audiosegment.py at master · MaxStrange/AudioSegment \- GitHub, [https://github.com/MaxStrange/AudioSegment/blob/master/audiosegment.py](https://github.com/MaxStrange/AudioSegment/blob/master/audiosegment.py)  
> 39. How to Concatenate Audio Files in Python \- GeeksforGeeks, [https://www.geeksforgeeks.org/python/how-to-concatenate-audio-files-in-python/](https://www.geeksforgeeks.org/python/how-to-concatenate-audio-files-in-python/)  
> 40. audio-effects 0.22 \- PyPI, [https://pypi.org/project/audio-effects/](https://pypi.org/project/audio-effects/)  
> 41. PyDub code to get rid of those annoying gaps at the start of your riffs :) : r/riffusion \- Reddit, [https://www.reddit.com/r/riffusion/comments/12j4qsb/pydub\_code\_to\_get\_rid\_of\_those\_annoying\_gaps\_at/](https://www.reddit.com/r/riffusion/comments/12j4qsb/pydub_code_to_get_rid_of_those_annoying_gaps_at/)  
> 42. Set Audio for ImageClip using MoviePy \- python \- Stack Overflow, [https://stackoverflow.com/questions/64628311/set-audio-for-imageclip-using-moviepy](https://stackoverflow.com/questions/64628311/set-audio-for-imageclip-using-moviepy)  
> 43. No audio when adding Mp3 to VideoFileClip MoviePy \- Stack Overflow, [https://stackoverflow.com/questions/40445885/no-audio-when-adding-mp3-to-videofileclip-moviepy](https://stackoverflow.com/questions/40445885/no-audio-when-adding-mp3-to-videofileclip-moviepy)  
> 44. Add audio to video using moviepy \- python \- Stack Overflow, [https://stackoverflow.com/questions/72926503/add-audio-to-video-using-moviepy](https://stackoverflow.com/questions/72926503/add-audio-to-video-using-moviepy)

[image1]: <data:image/png;base64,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>