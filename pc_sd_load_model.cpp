#include "DDImage/NoIop.h"
#include "DDImage/Row.h"
#include "DDImage/Knobs.h"
#include "DDImage/NukeWrapper.h"
#include "DDImage/Executable.h"
#include <memory>

// Include Stable Diffusion headers
#include "stable-diffusion.h"
#include "stable_diffusion_wrapper.h"


using namespace DD::Image;

static const char* const CLASS = "pc_sd_load_model";
static const char* const HELP = "Stable Diffusion For Nuke";

class pc_sd_load_model : public NoIop,  Executable, public model_loaderNode {

    int n_threads = -1;
    const char* model_path = "";
    const char* diffusion_model_path = "";
    const char* high_noise_diffusion_model_path = "";

    const char* embedding_dir = "";
    const char* photo_maker_path = "";

    const char* clip_l_path = "";
    const char* clip_g_path = "";
    const char* clip_vision_path = "";
    const char* t5xxl_path = "";

    const char* llm_path = "";
    const char* llm_vision_path = "";


    const char* vae_path = "";
    const char* taesd_path = "";
    const char* control_net_path = "";

    const char* lora_apply_mode = "auto";    
    const char* lora_model_dir = "";

    bool convert_weights = false;
    int weight_type = 0;
    const char* tensor_type_rules = ""; // (example: \"^vae\\.=f16,model\\.=q8_0\")

    bool vae_decode_only = false;
    bool offload_params_to_cpu = true;
    bool keep_clip_on_cpu = false;
    bool keep_control_net_on_cpu = false;
    bool keep_vae_on_cpu = false;

    bool diffusion_flash_attn = true;

    bool diffusion_conv_direct = false;
    bool vae_conv_direct = false;

    bool chroma_use_dit_mask = true;
    bool chroma_use_t5_mask = false;
    int chroma_t5_mask_pad = 1;
    float flow_shift = -1.0f;

    sd_ctx_t* sd_ctx ;

    bool clear_ctxt;

    const char* internaldata;
    virtual Executable* executable() { return this; } 

public:
    pc_sd_load_model(Node* node) : NoIop(node), Executable(this) , sd_ctx(nullptr) {
        
    }

    bool debug_mode = true;
    std::atomic<unsigned> m_progress{0};
    std::string m_progress_message;

    void beginExecuting(){}
    void endExecuting(){}
    void execute();

    unsigned int getFrameProgress() const override {
        return m_progress.load(std::memory_order_relaxed);
    }
    std::string getFrameProgressMessage() const override {
        return m_progress_message;
    }

    void create_context() {
        if (sd_ctx != NULL) {
            free_sd_ctx(sd_ctx);
            sd_ctx = NULL;
        }
        if (sd_ctx == NULL) {
            printf("creating new sd_context\n");
            
            sd_ctx_params_t sd_ctx_params;
            sd_ctx_params_init(&sd_ctx_params);
            
            sd_ctx_params.model_path = model_path;
            sd_ctx_params.clip_l_path = clip_l_path;
            sd_ctx_params.clip_g_path = clip_g_path;
            sd_ctx_params.clip_vision_path = clip_vision_path;
            sd_ctx_params.t5xxl_path = t5xxl_path;
            sd_ctx_params.llm_path = llm_path;
            sd_ctx_params.llm_vision_path = llm_vision_path;
            sd_ctx_params.diffusion_model_path = diffusion_model_path;
            sd_ctx_params.high_noise_diffusion_model_path = high_noise_diffusion_model_path;
            sd_ctx_params.vae_path = vae_path;
            sd_ctx_params.taesd_path = taesd_path;
            sd_ctx_params.control_net_path = control_net_path;
            sd_ctx_params.lora_model_dir = lora_model_dir;
            sd_ctx_params.embedding_dir = embedding_dir;
            sd_ctx_params.photo_maker_path = photo_maker_path;
            sd_ctx_params.tensor_type_rules = tensor_type_rules;
            sd_ctx_params.vae_decode_only = vae_decode_only;
            sd_ctx_params.free_params_immediately = false;
            sd_ctx_params.n_threads = n_threads;
            sd_ctx_params.wtype = SD_TYPE_COUNT;//wtype;
            sd_ctx_params.rng_type = CUDA_RNG;
            sd_ctx_params.sampler_rng_type = CUDA_RNG;
            sd_ctx_params.prediction = DEFAULT_PRED;
            sd_ctx_params.lora_apply_mode = str_to_lora_apply_mode(lora_apply_mode);
            sd_ctx_params.offload_params_to_cpu = offload_params_to_cpu;
            sd_ctx_params.keep_clip_on_cpu = keep_clip_on_cpu;
            sd_ctx_params.keep_control_net_on_cpu = keep_control_net_on_cpu;
            sd_ctx_params.keep_vae_on_cpu = keep_vae_on_cpu;
            sd_ctx_params.diffusion_flash_attn = diffusion_flash_attn;
            sd_ctx_params.tae_preview_only = true;
            sd_ctx_params.diffusion_conv_direct = diffusion_conv_direct;
            sd_ctx_params.vae_conv_direct = vae_conv_direct;
            sd_ctx_params.chroma_use_dit_mask = chroma_use_dit_mask;
            sd_ctx_params.chroma_use_t5_mask = chroma_use_t5_mask;
            sd_ctx_params.chroma_t5_mask_pad = chroma_t5_mask_pad;
            sd_ctx_params.flow_shift = flow_shift > 0 ? flow_shift : INFINITY;

            sd_ctx = new_sd_ctx(&sd_ctx_params);
            
            if (sd_ctx == NULL) {
                printf("new_sd_ctx_t failed\n");
            }  
        }
    }

    void _validate(bool for_real)
    {
        Format *customFormat = new Format(int(512), int(512));
        info_.format(*customFormat);
        info_.full_size_format(*customFormat);
        info_.x(0);
        info_.y(0);
        info_.r(int(512));
        info_.t(int(512));
        info_.turn_on(Mask_RGBA);    
    }

    sd_ctx_t* get_ctxt() const override {
        return sd_ctx;
    }

    void knobs(Knob_Callback f) override {
    const char* renderScript = "nuke.execute(nuke.thisNode(), nuke.frame(), nuke.frame(), 1)";
    PyScript_knob(f, renderScript, "Load Model");
    Tooltip(f, "Load the model.");
    Bool_knob(f, &debug_mode, "debug_mode", "debug_mode");
    Tooltip(f, "Enable debug mode.");    
    SetFlags(f, Knob::STARTLINE );     
    Bool_knob(f, &clear_ctxt,"clear","clear");
    Tooltip(f, "Clear the context.");

    BeginGroup(f, "Model Files");
    File_knob(f, &model_path, "model", "model");
    Tooltip(f, "Path to full model.");
    File_knob(f, &diffusion_model_path, "diffusion_model", "diffusion_model");
    Tooltip(f, "Path to the standalone diffusion model.");
    File_knob(f, &high_noise_diffusion_model_path, "high_noise_diffusion_model", "high_noise_diffusion_model");
    Tooltip(f, "Path to the standalone high noise diffusion model.");

    File_knob(f, &clip_l_path, "clip_l", "clip_l");
    Tooltip(f, "Path to the clip-l text encoder.");
    File_knob(f, &clip_g_path, "clip_g", "clip_g");
    Tooltip(f, "Path to the clip-g text encoder.");
    File_knob(f, &clip_vision_path, "clip_vision", "clip_vision");
    Tooltip(f, "Path to the clip-vision encoder.");
    File_knob(f, &t5xxl_path, "t5xxl", "t5xxl");
    Tooltip(f, "Path to the t5xxl text encoder.");

    File_knob(f, &llm_path, "llm", "llm");
    Tooltip(f, "Path to the llm text encoder. For example: (qwenvl2.5 for qwen-image, mistral-small3.2 for flux2, ...).");
    File_knob(f, &llm_vision_path, "llm_vision", "llm_vision");
    Tooltip(f, "Path to the llm vit.");

    File_knob(f, &vae_path, "vae", "vae");
    Tooltip(f, "Path to standalone vae model.");
    File_knob(f, &taesd_path, "taesd", "taesd");
    Tooltip(f, "Path to taesd. Using Tiny AutoEncoder for fast decoding (low quality).");
    File_knob(f, &control_net_path, "controlnet", "controlnet");
    Tooltip(f, "Path to control net model.");

    File_knob(f, &lora_model_dir, "lora_models_directory", "lora_models_directory");
    Tooltip(f, "Lora model directory.");

    File_knob(f, &embedding_dir, "embedding_dir", "embedding_dir");
    Tooltip(f, "Embeddings directory.");
    File_knob(f, &photo_maker_path, "photo_maker_path", "photo_maker_path");
    Tooltip(f, "Path to PHOTOMAKER model.");
    

    EndGroup(f);

    Bool_knob(f, &vae_decode_only, "vae_decode_only", "vae_decode_only"); 
    SetFlags(f, Knob::STARTLINE );

    BeginGroup(f, "Optimization");

    Int_knob(f, &n_threads, "n_threads", "n_threads"); 
    Tooltip(f, "Number of threads to use during computation (default: -1). If threads <= 0, then threads will be set to the number of CPU physical cores."); 
    SetFlags(f, Knob::STARTLINE );

    //Bool_knob(f, &convert_weights, "convert_weights", "convert_weights");
    //Tooltip(f, "Convert weights.");
    //SetFlags(f, Knob::STARTLINE ); 
    //Enumeration_knob(f, &weight_type, weight_type_names, "weight_type", "weight_type"); 
    //Tooltip(f, "Weight type."); 
    
    Bool_knob(f, &offload_params_to_cpu, "offload_params_to_cpu", "offload_params_to_cpu");
    Tooltip(f, "Offload params to cpu after generation ( recomended ).");
    SetFlags(f, Knob::STARTLINE );    
    Bool_knob(f, &keep_clip_on_cpu, "keep_clip_on_cpu", "keep_clip_on_cpu");
    Tooltip(f, "Keep clip on cpu.");
    SetFlags(f, Knob::STARTLINE ); 
    Bool_knob(f, &keep_control_net_on_cpu, "keep_control_net_on_cpu", "keep_control_net_on_cpu");
    Tooltip(f, "Keep control net on cpu.");
    SetFlags(f, Knob::STARTLINE ); 
    Bool_knob(f, &keep_vae_on_cpu, "keep_vae_on_cpu", "keep_vae_on_cpu");    
    Tooltip(f, "Keep vae on cpu.");    
    SetFlags(f, Knob::STARTLINE );

    Bool_knob(f, &diffusion_flash_attn, "diffusion_flash_attn", "diffusion_flash_attn");    
    Tooltip(f, "Diffusion flash attention.");    
    SetFlags(f, Knob::STARTLINE ); 

    Bool_knob(f, &diffusion_conv_direct, "diffusion_conv_direct", "diffusion_conv_direct");    
    Tooltip(f, "use ggml_conv2d_direct in the diffusion model.");    
    SetFlags(f, Knob::STARTLINE ); 
    Bool_knob(f, &vae_conv_direct, "vae_conv_direct", "vae_conv_direct");    
    Tooltip(f, "use ggml_conv2d_direct in the vae model.");    
    SetFlags(f, Knob::STARTLINE ); 
    EndGroup(f);
    BeginGroup(f, "Advanced Chroma Options");
    SetFlags(f, Knob::STARTLINE );
    Bool_knob(f, &chroma_use_dit_mask, "chroma_use_dit_mask", "chroma_use_dit_mask");    
    Tooltip(f, "Chroma use dit mask.");    
    SetFlags(f, Knob::STARTLINE );
    Bool_knob(f, &chroma_use_t5_mask, "chroma_use_t5_mask", "chroma_use_t5_mask");    
    Tooltip(f, "Chroma use t5 mask.");    
    SetFlags(f, Knob::STARTLINE );
    Int_knob(f, &chroma_t5_mask_pad, "chroma_t5_mask_pad", "chroma_t5_mask_pad");    
    Tooltip(f, "T5 mask pad size of chroma.");    
    SetFlags(f, Knob::STARTLINE );
    EndGroup(f);

    Float_knob(f, &flow_shift, "flow_shift", "flow_shift");    
    SetFlags(f, Knob::STARTLINE );
    }
    
  const char* Class() const { return desc.name; };
  const char* node_help() const { return HELP; };
  static const Iop::Description desc;  
};

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    pc_sd_load_model* node = (pc_sd_load_model*)data;
    const char* level_str;
    FILE* out_stream = (level == SD_LOG_ERROR) ? stderr : stdout;

    if (!log || (!node->debug_mode && level <= SD_LOG_DEBUG)) {
        return;
    }
    switch (level) {
        case SD_LOG_DEBUG:
            level_str = "DEBUG";
            break;
        case SD_LOG_INFO:
            level_str = "INFO";
            break;
        case SD_LOG_WARN:
            level_str = "WARN";
            break;
        case SD_LOG_ERROR:
            level_str = "ERROR";
            break;
        default: /* Potential future-proofing */
            level_str = "?????";
            break;
    }

    fprintf(out_stream, "[%-5s] ", level_str);

    fputs(log, out_stream);
    fflush(out_stream);
    node->m_progress_message =log;
}

inline void sd_prog_call(int step, int steps, float time, void* data){
    unsigned p = static_cast<unsigned>((step) * 100 / steps);
    pc_sd_load_model* node = (pc_sd_load_model*)data;
    node->m_progress.store(p, std::memory_order_relaxed);
    nuke_pretty_progress(step, steps, time);

}

void pc_sd_load_model::execute() {
    sd_set_log_callback(sd_log_cb, this);
    sd_set_progress_callback(sd_prog_call, this);
    m_progress.store(0, std::memory_order_relaxed);
    m_progress_message = "Loading Model";
    if (clear_ctxt) {
        if (sd_ctx != NULL) {
            free_sd_ctx(sd_ctx);
            sd_ctx = NULL;
        }
    }else{
        create_context();
    }
}

static Op* buildCustomNode(Node* node) { 
  return new pc_sd_load_model(node);
}
const Op::Description pc_sd_load_model::desc(CLASS, "pc_nuke_diffusion", buildCustomNode);