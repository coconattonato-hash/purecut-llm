// Jembatan JNI minimal: llama.cpp + mtmd (vision) untuk metadata gambar offline.
// Satu model dimuat dalam satu waktu. Semua pemanggilan dari Java diserialkan (synchronized).
#include <jni.h>
#include <atomic>
#include <string>
#include <vector>
#include <cstring>
#include <chrono>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#ifdef __ANDROID__
#include <android/log.h>
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PureCutLlm", __VA_ARGS__)
#else
#include <cstdio>
#define LOGE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)
#endif

static llama_model   * g_model = nullptr;
static llama_context * g_ctx   = nullptr;
static mtmd_context  * g_mtmd  = nullptr;
static int32_t         g_batch = 512;
static std::atomic<bool> g_cancel(false);
static std::string     g_err;

static std::string g_lastlog;
static void quiet_log(enum ggml_log_level lvl, const char * text, void *) {
    if (lvl >= GGML_LOG_LEVEL_ERROR) {
        LOGE("%s", text);
        g_lastlog = text ? text : "";
        while (!g_lastlog.empty() && (g_lastlog.back() == '\n' || g_lastlog.back() == ' ')) g_lastlog.pop_back();
        if (g_lastlog.size() > 160) g_lastlog.resize(160);
    }
}

static void do_free() {
    if (g_mtmd)  { mtmd_free(g_mtmd); g_mtmd = nullptr; }
    if (g_ctx)   { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}

static std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return "";
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string r(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return r;
}

extern "C" {

JNIEXPORT jstring JNICALL Java_com_purecut_app_Llm_nLoad(JNIEnv * env, jclass, jstring jmodel, jstring jmmproj, jint threads, jint nctx) {
    do_free();
    g_err.clear();
    llama_log_set(quiet_log, nullptr);
    mtmd_log_set(quiet_log, nullptr);
    llama_backend_init();
    std::string model = jstr(env, jmodel), mmproj = jstr(env, jmmproj);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = true;
    g_model = llama_model_load_from_file(model.c_str(), mp);
    if (!g_model) { do_free(); return env->NewStringUTF("Gagal memuat model (file rusak, belum lengkap, atau RAM tidak cukup)"); }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = nctx > 0 ? nctx : 4096;
    cp.n_batch = g_batch;
    cp.n_ubatch = g_batch;
    cp.n_threads = threads > 0 ? threads : 4;
    cp.n_threads_batch = cp.n_threads;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { do_free(); return env->NewStringUTF("Gagal membuat konteks (RAM tidak cukup?)"); }

    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.print_timings = false;
    vp.warmup = false;
    vp.n_threads = cp.n_threads;
    g_mtmd = mtmd_init_from_file(mmproj.c_str(), g_model, vp);
    if (!g_mtmd) { do_free(); return env->NewStringUTF("Gagal memuat bagian vision (mmproj)"); }
    if (!mtmd_support_vision(g_mtmd)) { do_free(); return env->NewStringUTF("Model ini tidak mendukung gambar"); }
    return env->NewStringUTF("");
}

JNIEXPORT void JNICALL Java_com_purecut_app_Llm_nFree(JNIEnv *, jclass) { do_free(); }
JNIEXPORT void JNICALL Java_com_purecut_app_Llm_nCancel(JNIEnv *, jclass) { g_cancel = true; }
JNIEXPORT jboolean JNICALL Java_com_purecut_app_Llm_nLoaded(JNIEnv *, jclass) { return g_mtmd != nullptr; }
JNIEXPORT jstring JNICALL Java_com_purecut_app_Llm_nError(JNIEnv * env, jclass) { return env->NewStringUTF(g_err.c_str()); }

// img boleh null (hanya teks). prompt sudah berisi marker media bila ada gambar.
// Mengembalikan byte UTF-8 hasil; null bila gagal (lihat nError).
JNIEXPORT jbyteArray JNICALL Java_com_purecut_app_Llm_nRun(JNIEnv * env, jclass, jbyteArray img, jstring jprompt, jint maxTok, jfloat temp, jboolean json) {
    g_err.clear();
    g_lastlog.clear();
    g_cancel = false;
    if (!g_ctx || !g_mtmd) { g_err = "Model belum dimuat"; return nullptr; }
    std::string prompt = jstr(env, jprompt);

    llama_memory_clear(llama_get_memory(g_ctx), true);

    mtmd_bitmap * bmp = nullptr;
    if (img) {
        jsize len = env->GetArrayLength(img);
        std::vector<unsigned char> buf((size_t) len);
        env->GetByteArrayRegion(img, 0, len, (jbyte *) buf.data());
        mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(g_mtmd, buf.data(), buf.size(), false);
        bmp = w.bitmap;
        if (!bmp) { g_err = "Gambar tidak bisa dibaca"; return nullptr; }
    }

    mtmd_input_text text{};
    text.text = prompt.c_str();
    text.text_len = prompt.size();
    text.add_special = false;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bms[1] = { bmp };
    int32_t r = mtmd_tokenize(g_mtmd, chunks, &text, bmp ? bms : nullptr, bmp ? 1 : 0);
    if (bmp) mtmd_bitmap_free(bmp);
    if (r != 0) { mtmd_input_chunks_free(chunks); g_err = "Gagal memproses prompt (kode " + std::to_string(r) + "): " + g_lastlog; return nullptr; }

    llama_pos n_past = 0;
    r = mtmd_helper_eval_chunks(g_mtmd, g_ctx, chunks, 0, 0, g_batch, true, &n_past);
    size_t n_in = mtmd_helper_get_n_tokens(chunks);
    mtmd_input_chunks_free(chunks);
    if (r != 0) { g_err = "Gagal menganalisis gambar (kode " + std::to_string(r) + "): " + g_lastlog; return nullptr; }
    if ((int) n_in + maxTok > (int) llama_n_ctx(g_ctx)) maxTok = (int) llama_n_ctx(g_ctx) - (int) n_in - 8;
    if (maxTok < 16) { g_err = "Konteks penuh"; return nullptr; }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (json) {
        static const char * GJSON =
            "root ::= \"{\" ws (pair (\",\" ws pair)*)? \"}\"\n"
            "pair ::= string ws \":\" ws value ws\n"
            "value ::= string | number | \"true\" | \"false\" | \"null\" | array | object\n"
            "object ::= \"{\" ws (pair (\",\" ws pair)*)? \"}\"\n"
            "array ::= \"[\" ws (value ws (\",\" ws value ws)*)? \"]\"\n"
            "string ::= \"\\\"\" ([^\"\\\\\\x00-\\x1f] | \"\\\\\" [\"\\\\/bfnrt])* \"\\\"\"\n"
            "number ::= \"-\"? [0-9]+ (\".\" [0-9]+)?\n"
            "ws ::= [ \\n]?\n";
        llama_sampler * gs = llama_sampler_init_grammar(llama_model_get_vocab(g_model), GJSON, "root");
        if (gs) llama_sampler_chain_add(smpl, gs); else LOGE("grammar JSON gagal diparse, lanjut tanpa grammar");
    }
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(128, 1.05f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp > 0 ? temp : 0.3f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    llama_batch batch = llama_batch_init(1, 0, 1);
    std::string out;
    char piece[256];
    bool fail = false;
    for (int i = 0; i < maxTok; i++) {
        if (g_cancel) { g_err = "Dibatalkan"; fail = true; break; }
        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        int n = llama_token_to_piece(vocab, tok, piece, (int) sizeof(piece), 0, false);
        if (n > 0) out.append(piece, (size_t) n);
        batch.n_tokens = 1;
        batch.token[0] = tok;
        batch.pos[0] = n_past++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = true;
        if (llama_decode(g_ctx, batch) != 0) { g_err = "Gagal menghasilkan teks"; fail = true; break; }
    }
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    if (fail) return nullptr;
    jbyteArray res = env->NewByteArray((jsize) out.size());
    env->SetByteArrayRegion(res, 0, (jsize) out.size(), (const jbyte *) out.data());
    return res;
}

} // extern "C"
