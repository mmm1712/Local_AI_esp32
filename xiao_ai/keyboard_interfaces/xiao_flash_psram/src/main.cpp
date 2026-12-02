#include <Arduino.h>
#include <SD.h>
#include <SPI.h>
#include <esp_heap_caps.h>
#include <esp_ota_ops.h>
#include <esp_partition.h>
#include <esp_timer.h>
#include <esp_system.h>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "digest.h"
#include "q4_register_offset_kernel.inc"
#include "../inference_core.h"
#include "q3_transcode.h"
#include "split_layout.h"
#include "canonical_input.h"
#include "round_chat.h"
#include "card_installer.h"
#include "pocketgpt_revision.h"
#include "tokenizer_runtime.h"
extern "C" esp_err_t __wrap_nvs_flash_init() { return ESP_OK; }

const Config* cfg=nullptr;
const uint8_t* partition=nullptr;
float *keys=nullptr,*values=nullptr;
bool failed=false;
uint64_t ioMicros=0;
static bool mounted=false, boardReady=false;
static uint8_t* resident=nullptr;
static const char* bootState="starting";
static uint64_t bootMicros=0;
static pocketlm::TokenizerRuntime tokenizer{};
static char decoded[512];
static size_t decodedBytes=0;
static uint64_t renderMicros=0;
static unsigned drawnPieces=0;
static unsigned requests=0;
static size_t bootReadBytes=0;
static unsigned sdReads=0;
static constexpr char payloadFile[]="/sd/PocketGPT-q3-e368e961.bin";
static constexpr char stagingFile[]="/sd/PocketGPT-q3-e368e961.part";
static constexpr char tokenizerFolder[]="/pocketgpt_xiao_told191130_v1";
static constexpr Asset tokenizerFiles[]={
    {"tokenizer_normalizer.bin",240019,"246254fee612530d7839af9c08943b83c48f4108dbf0f1990697c0eb017e147b"},
    {"tokenizer_encoder.bin",67147,"2c63866cd1f175ad4cefb216eafc26d44140854d89ede1303b754439352f1988"},
    {"tokenizer_decoder.bin",51357,"c191cee4ecb51feb9f3b33df831614787b4e3b4cbda9e058d605cc51f4463d84"},
};
alignas(16) static uint8_t transferBuffer[8192];
alignas(16) static uint16_t q3Lookup[4096];
alignas(16) static uint32_t q3Tile[8 * 1344 / 8];
static esp_partition_mmap_handle_t mapHandle;
static constexpr uint32_t partSize=0x740000;
uint64_t usec() { return esp_timer_get_time(); }
void cooperate() { yield(); }
static bool card() {
    if (!mounted) mounted=SD.begin(D2,SPI,20000000,"/sd",5,false);
    return mounted;
}
static bool check_hash(Digest& h,const char* wanted) {
    uint8_t bytes[32]={}; char hex[65]={};
    if (!h.finish(bytes)) return false;
    static const char digits[]="0123456789abcdef";
    for (int i=0;i<32;i++) {hex[2*i]=digits[bytes[i]>>4];hex[2*i+1]=digits[bytes[i]&15];}
    return !std::strcmp(hex,wanted);
}
static bool bytes_match(const uint8_t* ptr,size_t n,const char* expected) {
    Digest digest;
    if (!digest.start()) return false;
    for (size_t at=0;at<n;at+=8192) {
        if (!digest.update(ptr+at,std::min<size_t>(8192,n-at))) return false;
        yield();
    }
    return check_hash(digest,expected);
}
static bool file_matches(const char* path,const Asset& file) {
    struct stat statbuf{};
    if (stat(path,&statbuf) || uint32_t(statbuf.st_size)!=file.size) return false;
    int fd=open(path,O_RDONLY);
    if (fd<0) return false;
    Digest h; bool ok=h.start();
    for (unsigned size=0;ok && size<file.size;) {
        auto n=read(fd,transferBuffer,std::min<unsigned>(sizeof(transferBuffer),file.size-size));
        if (n<=0) ok=false;
        else {size+=n;ok=h.update(transferBuffer,n);}
        yield();
    }
    close(fd); return ok && check_hash(h,file.sha);
}
static void close_card() {
    if (mounted) SD.end();
    mounted=false;
    pinMode(D2,OUTPUT);
    digitalWrite(D2,HIGH);
}
static void* ext_alloc(size_t n) {
    return heap_caps_aligned_alloc(16,n,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
}
static bool allocate_split() {
    if (resident && keys && values) return true;
    const unsigned kvBytes=splitModel.depth*context*kvWidth*sizeof(float);
    resident=static_cast<uint8_t*>(ext_alloc(splitBytes));
    keys=static_cast<float*>(ext_alloc(kvBytes));
    values=static_cast<float*>(ext_alloc(kvBytes));
    if (keys && values && resident) return true;
    Serial.printf("PG DETAIL split PSRAM allocation free=%u largest=%u\n",ESP.getFreePsram(),
                  heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    free(keys); free(values); free(resident);
    keys=values=nullptr;
    resident=nullptr;
    return false;
}
static bool load_payload_from_card() {
    const int fd=open(payloadFile,O_RDONLY);
    if (fd<0) return false;
    struct stat info{};
    Digest digest;
    bool ok=!fstat(fd,&info) && info.st_size==splitBytes && digest.start();
    size_t offset=0;
    while (ok && offset<splitBytes) {
        ssize_t count=read(fd,transferBuffer,std::min<size_t>(sizeof(transferBuffer),splitBytes-offset));
        if (count<=0) {ok=false;break;}
        std::memcpy(resident+offset,transferBuffer,size_t(count));
        ok=digest.update(transferBuffer,size_t(count));
        offset+=size_t(count);
        yield();
    }
    close(fd);
    bootReadBytes=offset;
    return ok && check_hash(digest,splitSha);
}
static bool load_tokenizer() {
    File assets[3];
    for (unsigned i=0;i<3;i++) {
        char name[112], vfs[116];
        std::snprintf(name,sizeof(name),"%s/%s",tokenizerFolder,tokenizerFiles[i].filename);
        std::snprintf(vfs,sizeof(vfs),"/sd%s",name);
        if (!file_matches(vfs,tokenizerFiles[i])) return false;
        assets[i]=SD.open(name,FILE_READ);
        if (!assets[i]) return false;
    }
    return pocketlm::tokenizer_runtime_init(&tokenizer,&assets[0],&assets[1],&assets[2]);
}
static void set_boot_state(const char* state,const char* screen) {
    bootState=state;
    if (boardReady) lcdchat::setStatus(screen,cfg!=nullptr);
}
static void identify() {
    Serial.printf("PG UI v=flash-psram-round board_ok=%u state=%s ready=%u lcd=%u touch_i2c=%u sd_mounted=%u boot_us=%llu loaded_bytes=%zu psram_free=%u heap_free=%u requests=%u card_protocol=1 build=%s\n",
        boardReady,bootState,cfg!=nullptr,boardReady,lcdchat::controllerDetected(),mounted,
        bootMicros,bootReadBytes,ESP.getFreePsram(),ESP.getFreeHeap(),requests,POCKETGPT_REVISION);
}
static void boot_model() {
    const uint64_t start=usec();
    set_boot_state("loading","Loading PocketGPT...");
    Serial.println("PG BOOT flash");
    if (!bytes_match(partition,partSize,splitModel.flashSha)) {
        set_boot_state("flash_digest","Flash check failed");
    } else if (!card()) {
        set_boot_state("sd_missing","Insert microSD");
    } else if (!load_tokenizer()) {
        set_boot_state("tokenizer","Check microSD files");
    } else {
        Serial.printf("PG BOOT tokenizer_ready psram_largest=%u\n",
                      heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
        if (!allocate_split()) {
            set_boot_state("psram","PSRAM allocation failed");
            close_card();
            bootMicros=usec()-start;
            identify();
            return;
        }
        Serial.println("PG BOOT psram_ready");
        struct stat info{};
        if (stat(payloadFile,&info)) {
            if (errno==ENOENT) {
                set_boot_state("needs_provision","Copy PocketGPT-q3-e368e961.bin to microSD, then restart.");
            } else {
                set_boot_state("sd_read","Cannot read microSD. Check the card.");
            }
        } else if (!load_payload_from_card()) {
            set_boot_state("payload_digest","Model file check failed");
        } else {
            q3_transcode::init(q3Lookup);
            cfg=&splitModel;
            init_rope();
            set_boot_state("ready","");
        }
    }
    close_card();
    bootMicros=usec()-start;
    identify();
}
static bool persist_payload() {
    if (!card()) return false;
    struct stat info{};
    bool ok=stat(payloadFile,&info)!=0 && errno==ENOENT;
    int fd=ok?open(stagingFile,O_WRONLY|O_CREAT|O_EXCL,0600):-1;
    if (fd<0) {close_card();return false;}
    for (size_t offset=0;ok && offset<splitBytes;) {
        const size_t amount=std::min<size_t>(sizeof(transferBuffer),splitBytes-offset);
        std::memcpy(transferBuffer,resident+offset,amount);
        const ssize_t count=write(fd,transferBuffer,amount);
        if (count<=0) ok=false;
        else offset+=size_t(count);
        yield();
    }
    if (close(fd)) ok=false;
    const Asset payload{payloadFile,splitBytes,splitSha};
    if (ok) ok=file_matches(stagingFile,payload);
    if (ok) ok=stat(payloadFile,&info)!=0 && errno==ENOENT && rename(stagingFile,payloadFile)==0;
    if (!ok) unlink(stagingFile);
    close_card();
    return ok;
}
static bool provision_payload() {
    if (std::strcmp(bootState,"needs_provision") || !resident) return false;
    Serial.setTimeout(5000);
    for (unsigned offset=0;offset<splitBytes;) {
        const unsigned amount=std::min(4096u,splitBytes-offset);
        Serial.printf("PG CHUNK %u %u\n",offset,amount);
        Serial.flush();
        const size_t received=Serial.readBytes(reinterpret_cast<char*>(resident+offset),amount);
        if (received!=amount) {
            Serial.printf("PG DETAIL transfer offset=%u got=%zu expected=%u\n",offset,received,amount);
            return false;
        }
        offset+=amount;
        yield();
    }
    return bytes_match(resident,splitBytes,splitSha) && persist_payload();
}
bool embedding_row(unsigned id,float* out) {
    const auto* hot=reinterpret_cast<const uint16_t*>(resident+splitIdOffset);
    const auto* chosen=std::lower_bound(hot,hot+splitHotCount,uint16_t(id));
    if (chosen!=hot+splitHotCount && *chosen==id) {
        const auto* row=reinterpret_cast<const uint16_t*>(resident+splitEmbeddingOffset)+(chosen-hot)*width;
        for (int i=0;i<width;i++) out[i]=half_value(row[i]);
        return true;
    }
    const uint8_t* q=partition+cfg->head;
    const auto* scales=reinterpret_cast<const uint16_t*>(q+cfg->vocab*224);
    const auto* ids=reinterpret_cast<const uint32_t*>(scales+cfg->vocab*7);
    const auto* rq=reinterpret_cast<const int8_t*>(ids+5);
    const auto* rs=reinterpret_cast<const float*>(rq+5*width);
    for (unsigned repair=0;repair<5;repair++) if (id==ids[repair]) {
        for (int i=0;i<width;i++) out[i]=rq[repair*width+i]*rs[repair];
        return true;
    }
    const auto* packed=q+id*224;
    const auto* sc=scales+id*7;
    for (unsigned group=0;group<7;group++) {
        const float scale=half_value(sc[group]);
        for (unsigned j=0;j<32;j++) {
            unsigned code=packed[group*32+j];
            int low=code&15, high=code>>4;
            if (low>=8) low-=16;
            if (high>=8) high-=16;
            out[group*64+2*j]=scale*low;
            out[group*64+2*j+1]=scale*high;
        }
    }
    return true;
}
void matrix_vector(const MatrixSpec& m,const float* input,float* output) {
    if (failed) return;
    if (m.location==3) {
        const auto* codes=resident+m.q;
        const auto* scales=reinterpret_cast<const uint16_t*>(resident+m.s);
        for (unsigned row=0;row<m.rows;row+=8) {
            const unsigned rows=std::min(8u,m.rows-row);
            q3_transcode::words(codes+row*m.cols*3/8,q3Tile,rows*m.cols/8,q3Lookup);
            q4_register_offset(reinterpret_cast<const uint8_t*>(q3Tile),scales+row*m.cols/64,
                               rows,m.cols,input,output+row);
        }
        return;
    }
    if (m.location!=0) {failed=true;return;}
    const auto* q=partition+m.q;
    const auto* scales=reinterpret_cast<const uint16_t*>(partition+m.s);
    q4_register_offset(q,scales,m.rows,m.cols,input,output);
}

static void paint_token(const Answer& out) {
    const uint64_t start=usec();
    uint32_t ids[24];
    for (int i=0;i<out.count;i++) ids[i]=uint32_t(out.ids[i]);
    decodedBytes=0;
    if (pocketlm::tokenizer_runtime_decode(&tokenizer,ids,out.count,decoded,sizeof(decoded),&decodedBytes)) {
        lcdchat::paintReply(decoded,decodedBytes);
        ++drawnPieces;
    }
    renderMicros+=usec()-start;
}
void submit_question(const char* text,const char* source) {
    if (!cfg || !text || !*text || mounted) return;
    constexpr unsigned cap=24;
    const uint64_t started=usec();
    lcdchat::startReply(text);
    ++requests;
    Serial.printf("PG INPUT source=%s %s\n",source,text);
    char canonical[256];
    uint32_t question[context-cap-2];
    size_t encoded=0;
    if (!final_canonicalize_input(text,canonical,sizeof(canonical)) ||
        !pocketlm::tokenizer_runtime_encode(&tokenizer,canonical,std::strlen(canonical),
                                          question,sizeof(question)/sizeof(question[0]),&encoded) || !encoded) {
        lcdchat::finishReply("Try a shorter message.");
        Serial.println("PG UI INPUT_ERROR");
        return;
    }
    uint16_t prompt[context];
    prompt[0]=4;
    for (size_t i=0;i<encoded;i++) prompt[i+1]=uint16_t(question[i]);
    prompt[encoded+1]=5;
    Serial.print("PG PREFIX 4");
    for (size_t i=0;i<encoded;i++) Serial.printf(",%u",question[i]);
    Serial.println(",5");

    Answer out;
    decoded[0]=0;
    decodedBytes=0;
    renderMicros=0;
    drawnPieces=0;
    sdReads=0;
    if (!run_sequence(prompt,encoded+2,cap,out,nullptr,paint_token)) {
        lcdchat::finishReply("Generation failed.");
        Serial.println("PG ERR generation");
        return;
    }
    lcdchat::finishReply(nullptr);
    const uint64_t ready=usec()-started;
    Serial.printf("PG UI ANSWER prefill_us=%llu total_us=%llu first_us=%llu head_us=%llu render_us=%llu ready_us=%llu sd_us=%llu sd_reads=%u draws=%u ids=",
                  out.prefill,out.total,out.first,out.head,renderMicros,ready,out.io,sdReads,drawnPieces);
    for (int i=0;i<out.count;i++) Serial.printf("%s%d",i?",":"",out.ids[i]);
    Serial.println();
    Serial.printf("PG TEXT %s\n",decoded);
}
static void install_card_file(unsigned index) {
    const Asset payload{payloadFile, splitBytes, splitSha};
    const Asset& asset = index == 3 ? payload : tokenizerFiles[index];
    char path[128];
    if (index == 3) std::snprintf(path, sizeof(path), "%s", payloadFile);
    else std::snprintf(path, sizeof(path), "/sd%s/%s", tokenizerFolder, asset.filename);
    if (!card()) { Serial.println("PG ERR sd_missing"); return; }
    const char* error = nullptr;
    if (index < 3 && !SD.exists(tokenizerFolder) && !SD.mkdir(tokenizerFolder)) {
        error = "card-directory";
    } else {
        const auto oldTimeout = Serial.getTimeout();
        Serial.setTimeout(10000);
        error = card_installer::store(path, asset, transferBuffer, 4096, file_matches,
            [index](unsigned offset, uint8_t* data, unsigned count) {
                Serial.printf("PG CARD NEED %u %u %u\n", index, offset, count);
                Serial.flush();
                return Serial.readBytes(reinterpret_cast<char*>(data), count) == count;
            });
        Serial.setTimeout(oldTimeout);
    }
    close_card();
    if (error) Serial.printf("PG ERR card %u %s\n", index, error);
    else Serial.printf("PG CARD OK %u\n", index);
}

static void process(char* line) {
    if (!std::strcmp(line,"!status")) {identify();return;}
    if (!boardReady) {Serial.println("PG ERR device");return;}
    if (!std::strcmp(line, "!card-boot")) {
        cfg = nullptr;
        pocketlm::tokenizer_runtime_free(&tokenizer);
        boot_model();
        return;
    }
    if (!std::strncmp(line, "!card ", 6) && line[6] >= '0' && line[6] <= '3' && !line[7]) {
        install_card_file(unsigned(line[6] - '0'));
        return;
    }
    if (!std::strcmp(line,"!provision")) {
        if (!provision_payload()) {Serial.println("PG ERR provision");return;}
        Serial.println("PG STORED /PocketGPT-q3-e368e961.bin");
        return;
    }
    if (!std::strcmp(line,"!restart")) {
        Serial.println("PG RESTART");
        Serial.flush();
        delay(80);
        esp_restart();
        return;
    }
    int x=0,y=0;
    if (std::sscanf(line,"!tap %d %d",&x,&y)==2 && x>=0 && x<240 && y>=0 && y<240) {
        lcdchat::tap(x,y,"serial_keypad");
        Serial.println("PG TAP");
        return;
    }
    if (line[0]!='!') submit_question(line,"serial");
}
void setup() {
    const bool rxOk=Serial.setRxBufferSize(8192)>=8192;
    Serial.begin(115200);
    Serial.println("PG BOOT beginning");
    const auto* app=esp_ota_get_running_partition();
    auto* part=esp_partition_find_first(ESP_PARTITION_TYPE_DATA,static_cast<esp_partition_subtype_t>(0x40),"model");
    boardReady=rxOk &&
        ESP.getFlashChipSize()==8*1024*1024 && app && app->address==0x10000 && app->size==0xa0000 &&
        part && part->address==0xb0000 && part->size==partSize;
    if (boardReady) {
        const void* p=nullptr;
        boardReady=esp_partition_mmap(part,0,part->size,ESP_PARTITION_MMAP_DATA,&p,&mapHandle)==ESP_OK;
        partition=static_cast<const uint8_t*>(p);
    }
    if (!boardReady) {set_boot_state("device","");identify();return;}
    pinMode(D1,OUTPUT); digitalWrite(D1,HIGH);
    pinMode(D2,OUTPUT); digitalWrite(D2,HIGH);
    SPI.begin(D8,D9,D10,D2);
    lcdchat::init();
    Serial.println("PG BOOT lcd_ready");
    boot_model();
}
void loop() {
    static char line[lcdchat::inputCapacity];
    static size_t n=0;
    static bool overlong=false;
    while (Serial.available()) {
        const int value=Serial.read();
        if (value=='\n' || value=='\r') {
            if (n && !overlong) {line[n]=0;process(line);}
            n=0;
            overlong=false;
        } else if (value>0) {
            if (n+1<sizeof(line)) line[n++]=char(value);
            else overlong=true;
        }
    }
    if (boardReady) lcdchat::updateTouch();
    delay(1);
}
