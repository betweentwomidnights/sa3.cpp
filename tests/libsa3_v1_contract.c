#include "libsa3_training_v1.h"

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do {                                                     \
    if (!(condition)) {                                                           \
        fprintf(stderr, "contract check failed at %s:%d: %s\n",                 \
                __FILE__, __LINE__, #condition);                                  \
        return 1;                                                                 \
    }                                                                             \
} while (0)

_Static_assert(offsetof(sa3_error_v1, size) == 0, "size must lead error");
_Static_assert(offsetof(sa3_context_config_v1, size) == 0, "size must lead config");
_Static_assert(offsetof(sa3_audio_view_v1, size) == 0, "size must lead audio view");
_Static_assert(offsetof(sa3_request_v1, size) == 0, "size must lead request");
_Static_assert(offsetof(sa3_result_v1, size) == 0, "size must lead result");
_Static_assert(offsetof(sa3_api_v1, size) == 0, "size must lead API table");
_Static_assert(offsetof(sa3_training_config_v1, size) == 0, "size must lead training config");
_Static_assert(offsetof(sa3_training_step_v1, size) == 0, "size must lead training step");
_Static_assert(offsetof(sa3_training_audio_buffer_v1, size) == 0,
               "size must lead training audio buffer");
_Static_assert(offsetof(sa3_training_result_v1, size) == 0, "size must lead training result");

static sa3_training_audio_status_v1 SA3_CALL test_training_audio_loader(
    void* user, const char* path, uint32_t sample_rate, uint32_t channels,
    sa3_training_audio_buffer_v1* audio, sa3_error_v1* error) {
    (void)user; (void)path; (void)sample_rate; (void)channels; (void)audio; (void)error;
    return SA3_TRAINING_AUDIO_NOT_HANDLED_V1;
}

int main(void) {
    const sa3_api_v1* api = sa3_get_api(SA3_ABI_VERSION_1);
    CHECK(api != NULL);
    CHECK(sa3_get_api(0) == NULL);
    CHECK(sa3_get_api(SA3_ABI_VERSION_1 + 1) == NULL);
    CHECK(api->size >= SA3_API_V1_MIN_SIZE);
    CHECK(api->abi_version == SA3_ABI_VERSION_1);
    CHECK(api->runtime_version != NULL);
    CHECK(strstr(api->runtime_version(), "ABI 1") != NULL);

    sa3_context_config_v1 config;
    memset(&config, 0xA5, sizeof(config));
    config.size = sizeof(config);
    api->context_config_init(&config);
    CHECK(config.size == sizeof(config));
    CHECK(config.models_dir == NULL);
    CHECK(config.cpu_threads == 0);

    sa3_request_v1 request;
    memset(&request, 0xA5, sizeof(request));
    request.size = sizeof(request);
    api->request_init(&request);
    CHECK(request.size == sizeof(request));
    CHECK(request.operation == SA3_OPERATION_GENERATE_V1);
    CHECK(request.duration_seconds == 12.0);
    CHECK(request.steps == 8);
    CHECK(request.seed == -1);
    CHECK(request.cfg_scale == 1.0f);
    CHECK(request.distribution_shift == SA3_DISTRIBUTION_LOGSNR_V1);
    CHECK(request.distribution_shift_params[0] == 0.0f);
    CHECK(request.distribution_shift_params[1] == 0.0f);
    CHECK(request.distribution_shift_params[2] == 0.0f);
    CHECK(request.distribution_shift_params[3] == 0.0f);
    CHECK(request.residency == SA3_RESIDENCY_RESIDENT_V1);
    CHECK(request.input_audio.size == sizeof(sa3_audio_view_v1));
    CHECK(request.input_audio.layout == SA3_AUDIO_PLANAR_V1);
    CHECK(request.transform_noise_level == 0.85f);
    CHECK(request.generation_tail_padding_seconds == 6.0f);
    CHECK(request.continuation_tail_padding_seconds == 6.0f);
    CHECK(request.adapter_stride == sizeof(sa3_adapter_v1));
    CHECK(request.loudness.size == sizeof(sa3_loudness_v1));
    CHECK(request.loudness.peak_normalize == 1);
    CHECK(request.continuation.size == sizeof(sa3_continuation_v1));
    CHECK(request.continuation.splice_source == 1);
    /* Appended SAT fields: zero means "profile default", and the frozen prefix is unchanged. */
    CHECK(SA3_REQUEST_V1_MIN_SIZE <= SA3_REQUEST_V1_SAT_SIZE);
    CHECK(SA3_REQUEST_V1_SAT_SIZE <= sizeof(request));
    CHECK(SA3_REQUEST_V1_SAT_SIZE < SA3_REQUEST_V1_LEGACY_SCHEDULE_SIZE);
    CHECK(SA3_REQUEST_V1_LEGACY_SCHEDULE_SIZE <= sizeof(request));
    CHECK(request.sampler == SA3_SAMPLER_AUTO_V1);
    CHECK(request.sigma_min == 0.0f && request.sigma_max == 0.0f);
    CHECK(request.conditioning_seconds_start == 0.0);
    CHECK(request.conditioning_seconds_total == 0.0);
    CHECK(request.legacy_schedule == 0);

    struct future_request {
        sa3_request_v1 known;
        uint64_t future_tail;
    } future_request;
    memset(&future_request, 0xA5, sizeof(future_request));
    future_request.known.size = sizeof(future_request);
    api->request_init(&future_request.known);
    CHECK(future_request.known.size == sizeof(future_request));
    CHECK(future_request.known.steps == 8);
    CHECK(future_request.future_tail == UINT64_C(0xA5A5A5A5A5A5A5A5));

    sa3_loudness_v1 loudness;
    memset(&loudness, 0xA5, sizeof(loudness));
    loudness.size = sizeof(loudness);
    api->loudness_init(&loudness);
    CHECK(loudness.peak_normalize == 1);
    CHECK(loudness.peak_normalize_db == 2.0f);
    CHECK(loudness.limiter == 1);
    CHECK(loudness.limiter_ceiling_db == -0.3f);
    CHECK(loudness.latent_rescale == 1.0f);

    sa3_continuation_v1 continuation;
    memset(&continuation, 0xA5, sizeof(continuation));
    continuation.size = sizeof(continuation);
    api->continuation_init(&continuation);
    CHECK(continuation.splice_source == 1);
    CHECK(continuation.mask_overlap_seconds == 0.2f);
    CHECK(continuation.crossfade_seconds == 0.03f);
    CHECK(continuation.gain_match == 1);

    sa3_error_v1 error;
    memset(&error, 0, sizeof(error));
    error.size = sizeof(error);
    api->error_init(&error);
    CHECK(api->context_create(&config, NULL, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(error.code == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(error.message[0] != '\0');

    sa3_result_v1 result;
    memset(&result, 0, sizeof(result));
    result.size = sizeof(result);
    api->result_init(&result);
    CHECK(api->generate(NULL, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(result.samples == NULL);

    /* Published values; hosts compile them in. An unknown one fails before the context is read. */
    CHECK(SA3_SAMPLER_AUTO_V1 == 0 && SA3_SAMPLER_DPMPP_2M_SDE_V1 == 1 && SA3_SAMPLER_DPMPP_3M_SDE_V1 == 2);
    CHECK(SA3_SAMPLER_EULER_V1 == 3 && SA3_SAMPLER_DPMPP_V1 == 4 && SA3_SAMPLER_PINGPONG_V1 == 5);
    CHECK(request.sampler == SA3_SAMPLER_AUTO_V1);
    request.sampler = 99;
    CHECK(api->generate((sa3_context*)(uintptr_t)1, &request, &result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "unknown sampler") != NULL);
    request.sampler = SA3_SAMPLER_AUTO_V1;

    /* Exercise the public strided walk, not merely its initialized stride. The fake entry placed
     * at the tightly-packed offset has an empty path, while the real second entry at padded stride
     * has a non-finite strength. The expected diagnostic proves the walker reached the latter. A
     * deliberately non-null opaque context is safe because adapter validation returns first. */
    struct padded_adapter {
        sa3_adapter_v1 adapter;
        unsigned char padding[sizeof(sa3_adapter_v1)];
    } padded_adapters[2];
    memset(padded_adapters, 0, sizeof(padded_adapters));
    padded_adapters[0].adapter.size = sizeof(sa3_adapter_v1);
    padded_adapters[0].adapter.path_or_name = "first";
    padded_adapters[0].adapter.strength = 1.0f;
    {
        sa3_adapter_v1 tightly_packed_decoy;
        memset(&tightly_packed_decoy, 0, sizeof(tightly_packed_decoy));
        tightly_packed_decoy.size = sizeof(tightly_packed_decoy);
        tightly_packed_decoy.strength = 1.0f;
        memcpy(padded_adapters[0].padding, &tightly_packed_decoy,
               sizeof(tightly_packed_decoy));
    }
    padded_adapters[1].adapter.size = sizeof(sa3_adapter_v1);
    padded_adapters[1].adapter.path_or_name = "second";
    padded_adapters[1].adapter.strength = NAN;
    request.adapters = &padded_adapters[0].adapter;
    request.adapter_count = 2;
    request.adapter_stride = sizeof(struct padded_adapter);
    CHECK(api->generate((sa3_context*)(uintptr_t)1, &request, &result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "entry 1") != NULL);
    CHECK(strstr(error.message, "strength") != NULL);

    CHECK(api->filtered_adapter_init != NULL);
    sa3_filtered_adapter_v1 filtered[2];
    for (size_t i = 0; i < 2; ++i) {
        memset(&filtered[i], 0xA5, sizeof(filtered[i]));
        filtered[i].adapter.size = sizeof(filtered[i]);
        api->filtered_adapter_init(&filtered[i]);
        CHECK(filtered[i].adapter.size == sizeof(filtered[i]));
        CHECK(filtered[i].adapter.strength == 1.0f);
        CHECK(filtered[i].layer_filter == NULL);
        filtered[i].adapter.path_or_name = "adapter";
        filtered[i].layer_filter = "[0-4096]";
    }
    /* The first entry advertises the old prefix despite the larger stride. Its tail is ignored. */
    filtered[0].adapter.size = sizeof(sa3_adapter_v1);
    request.adapters = &filtered[0].adapter;
    request.adapter_stride = sizeof(filtered[0]);
    CHECK(api->generate((sa3_context*)(uintptr_t)1, &request, &result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "entry 1") != NULL);
    CHECK(strstr(error.message, "layer_filter") != NULL);

    CHECK(api->scheduled_adapter_init != NULL);
    sa3_scheduled_adapter_v1 scheduled[2];
    for (size_t i = 0; i < 2; ++i) {
        memset(&scheduled[i], 0xA5, sizeof(scheduled[i]));
        scheduled[i].filtered.adapter.size = sizeof(scheduled[i]);
        api->scheduled_adapter_init(&scheduled[i]);
        CHECK(scheduled[i].filtered.adapter.size == sizeof(scheduled[i]));
        CHECK(scheduled[i].filtered.adapter.strength == 1.0f);
        CHECK(scheduled[i].filtered.layer_filter == NULL);
        CHECK(scheduled[i].sigma_min == 0.0f && scheduled[i].sigma_max == 1.0f);
        scheduled[i].filtered.adapter.path_or_name = "adapter";
        scheduled[i].sigma_min = NAN;
    }
    scheduled[0].filtered.adapter.size = sizeof(sa3_filtered_adapter_v1);
    request.adapters = &scheduled[0].filtered.adapter;
    request.adapter_stride = sizeof(scheduled[0]);
    CHECK(api->generate((sa3_context*)(uintptr_t)1, &request, &result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "entry 1") != NULL);
    CHECK(strstr(error.message, "interval") != NULL);
    request.adapters = NULL;
    request.adapter_count = 0;
    request.adapter_stride = sizeof(sa3_adapter_v1);

    /* Lanes. The table slots are how a host detects support, so they are pinned non-null. The
     * initializer sets the recommended blend, and only for a caller whose struct has those fields. */
    CHECK(api->lane_init != NULL);
    CHECK(api->adapter_info != NULL);
    CHECK(api->reserved[0] == NULL);
    CHECK(SA3_REQUEST_V1_LEGACY_SCHEDULE_SIZE < SA3_REQUEST_V1_LANES_SIZE);
    CHECK(SA3_REQUEST_V1_LANES_SIZE <= sizeof(request));
    CHECK(request.lanes == NULL);
    CHECK(request.lane_count == 0);
    CHECK(request.lane_stride == sizeof(sa3_lane_v1));
    CHECK(request.lane_isolation == 1.0f);
    CHECK(request.lane_isolation_until == 0.0f);
    CHECK(request.lane_average_until == 0.9f);
    {
        sa3_request_v1 older;
        memset(&older, 0xA5, sizeof(older));
        older.size = SA3_REQUEST_V1_LEGACY_SCHEDULE_SIZE;
        api->request_init(&older);
        CHECK(older.steps == 8);
        CHECK(older.lane_stride == UINT32_C(0xA5A5A5A5));
    }

    sa3_lane_v1 lane;
    memset(&lane, 0xA5, sizeof(lane));
    lane.size = sizeof(lane);
    api->lane_init(&lane);
    CHECK(lane.size == sizeof(lane));
    CHECK(lane.adapters == NULL);
    CHECK(lane.adapter_count == 0);
    CHECK(lane.adapter_stride == sizeof(sa3_adapter_v1));
    CHECK(lane.envelope == NULL);
    CHECK(lane.envelope_point_count == 0);
    CHECK(lane.prompt == NULL);
    {
        struct future_lane {
            sa3_lane_v1 known;
            uint64_t future_tail;
        } future_lane;
        memset(&future_lane, 0xA5, sizeof(future_lane));
        future_lane.known.size = sizeof(future_lane);
        api->lane_init(&future_lane.known);
        CHECK(future_lane.future_tail == UINT64_C(0xA5A5A5A5A5A5A5A5));
    }

    /* As with adapters, a fake context is safe because lane validation returns first. */
    {
        const float ok_points[4] = {0.0f, 0.0f, 10.0f, 1.0f};
        const float nan_point[2] = {0.0f, NAN};
        const float hot_point[2] = {0.0f, 101.0f};
        sa3_context* fake = (sa3_context*)(uintptr_t)1;
        struct padded_lane {
            sa3_lane_v1 lane;
            unsigned char padding[sizeof(sa3_lane_v1)];
        } padded_lanes[2];
        memset(padded_lanes, 0, sizeof(padded_lanes));
        padded_lanes[0].lane = lane;
        padded_lanes[0].lane.envelope = ok_points;
        padded_lanes[0].lane.envelope_point_count = 2;
        padded_lanes[0].lane.prompt = "first";
        {
            /* A decoy at the tightly-packed offset would pass; the walker must step over it. */
            sa3_lane_v1 tightly_packed_decoy = padded_lanes[0].lane;
            memcpy(padded_lanes[0].padding, &tightly_packed_decoy, sizeof(tightly_packed_decoy));
        }
        padded_lanes[1].lane = lane;
        request.lanes = &padded_lanes[0].lane;
        request.lane_count = 2;
        request.lane_stride = sizeof(struct padded_lane);
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "lane entry 1") != NULL);
        CHECK(strstr(error.message, "envelope point") != NULL);

        padded_lanes[1].lane.envelope = nan_point;
        padded_lanes[1].lane.envelope_point_count = 1;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "finite") != NULL);

        padded_lanes[1].lane.envelope = hot_point;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "[0, 100]") != NULL);

        padded_lanes[1].lane.envelope_point_count = SA3_MAX_LANE_POINTS_V1 + 1;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "256") != NULL);

        {
            sa3_adapter_v1 bad_adapter;
            memset(&bad_adapter, 0, sizeof(bad_adapter));
            bad_adapter.size = sizeof(bad_adapter);
            bad_adapter.path_or_name = "bad";
            bad_adapter.strength = NAN;
            padded_lanes[1].lane.envelope = ok_points;
            padded_lanes[1].lane.envelope_point_count = 2;
            padded_lanes[1].lane.adapters = &bad_adapter;
            padded_lanes[1].lane.adapter_count = 1;
            CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
            CHECK(strstr(error.message, "lane entry 1 adapter entry 0") != NULL);
            CHECK(strstr(error.message, "strength") != NULL);
            padded_lanes[1].lane.adapters = &filtered[1].adapter;
            padded_lanes[1].lane.adapter_stride = sizeof(filtered[1]);
            CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
            CHECK(strstr(error.message, "lane entry 1 adapter entry 0") != NULL);
            CHECK(strstr(error.message, "layer_filter") != NULL);
            scheduled[1].sigma_min = 0.5f;
            padded_lanes[1].lane.adapters = &scheduled[1].filtered.adapter;
            padded_lanes[1].lane.adapter_stride = sizeof(scheduled[1]);
            CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
            CHECK(strstr(error.message, "without LoRA automation") != NULL);
            padded_lanes[1].lane.adapters = NULL;
            padded_lanes[1].lane.adapter_count = 0;
            request.adapters = &scheduled[1].filtered.adapter;
            request.adapter_count = 1;
            request.adapter_stride = sizeof(scheduled[1]);
            CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
            CHECK(strstr(error.message, "without LoRA automation") != NULL);
            request.adapters = NULL;
            request.adapter_count = 0;
            request.adapter_stride = sizeof(sa3_adapter_v1);
        }

        request.lane_isolation = -1.0f;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "lane_isolation") != NULL);
        request.lane_isolation = 1.0f;
        request.lane_average_until = NAN;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "lane_average_until") != NULL);
        request.lane_average_until = 0.9f;

        request.lane_count = SA3_MAX_LANES_V1 + 1;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "8 lanes") != NULL);

        request.lane_count = 1;
        request.lane_stride = sizeof(sa3_lane_v1) - 1;
        CHECK(api->generate(fake, &request, &result, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(strstr(error.message, "lane array") != NULL);
    }
    request.lanes = NULL;
    request.lane_count = 0;
    request.lane_stride = sizeof(sa3_lane_v1);

    {
        sa3_adapter_info_v1 info;
        memset(&info, 0, sizeof(info));
        info.size = sizeof(info);
        CHECK(api->adapter_info(NULL, &info, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(api->adapter_info("x.gguf", NULL, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
        CHECK(api->adapter_info("/nonexistent-sa3-adapter-for-the-contract-test.gguf", &info, &error)
              == SA3_STATUS_IO_ERROR_V1);
    }

    api->result_free(&result);
    api->result_free(&result);
    CHECK(result.size == sizeof(result));
    CHECK(result.samples == NULL);

    struct future_result {
        sa3_result_v1 known;
        uint64_t future_tail;
    } future_result;
    memset(&future_result, 0xA5, sizeof(future_result));
    future_result.known.size = sizeof(future_result);
    future_result.known.samples = NULL;
    future_result.future_tail = UINT64_C(0x123456789ABCDEF0);
    api->result_free(&future_result.known);
    CHECK(future_result.known.size == sizeof(future_result));
    CHECK(future_result.future_tail == UINT64_C(0x123456789ABCDEF0));

    const sa3_training_api_v1* training = sa3_get_training_api(SA3_TRAINING_ABI_VERSION_1);
    CHECK(training != NULL);
    CHECK(sa3_get_training_api(0) == NULL);
    CHECK(sa3_get_training_api(SA3_TRAINING_ABI_VERSION_1 + 1) == NULL);
    CHECK(training->size >= SA3_TRAINING_API_V1_MIN_SIZE);
    CHECK(training->abi_version == SA3_TRAINING_ABI_VERSION_1);
    CHECK(training->error_init != NULL);

    sa3_training_config_v1 training_config;
    memset(&training_config, 0xA5, sizeof(training_config));
    training_config.size = sizeof(training_config);
    training->config_init(&training_config);
    CHECK(training_config.steps == 10000);
    CHECK(training_config.rank == 16);
    CHECK(training_config.learning_rate == 1.0e-4f);
    CHECK(training_config.frames == 512);
    CHECK(training_config.batch_size == 1);
    CHECK(training_config.checkpoint_every == 500);
    CHECK(training_config.pre_encode == 1);
    CHECK(training_config.seed == 42);
    CHECK(training_config.latents_cache == 1);

    struct future_training_config {
        sa3_training_config_v1 known;
        uint64_t future_tail;
    } future_training_config;
    memset(&future_training_config, 0xA5, sizeof(future_training_config));
    future_training_config.known.size = sizeof(future_training_config);
    future_training_config.future_tail = UINT64_C(0x123456789ABCDEF0);
    training->config_init(&future_training_config.known);
    CHECK(future_training_config.known.size == sizeof(future_training_config));
    CHECK(future_training_config.known.steps == 10000);
    CHECK(future_training_config.future_tail == UINT64_C(0x123456789ABCDEF0));

    sa3_training_callbacks_v1 training_callbacks;
    memset(&training_callbacks, 0xA5, sizeof(training_callbacks));
    training_callbacks.size = sizeof(training_callbacks);
    training->callbacks_init(&training_callbacks);
    CHECK(training_callbacks.on_log == NULL);
    CHECK(training_callbacks.user == NULL);

    sa3_training_result_v1 training_result;
    memset(&training_result, 0xA5, sizeof(training_result));
    training_result.size = sizeof(training_result);
    training->result_init(&training_result);
    CHECK(training_result.completed_steps == 0);
    memset(&error, 0xA5, sizeof(error));
    error.size = sizeof(error);
    training->error_init(&error);
    CHECK(error.code == SA3_STATUS_OK_V1);
    CHECK(error.message[0] == '\0');

    struct future_training_result {
        sa3_training_result_v1 known;
        uint64_t future_tail;
    } future_training_result;
    memset(&future_training_result, 0xA5, sizeof(future_training_result));
    future_training_result.known.size = sizeof(future_training_result);
    future_training_result.future_tail = UINT64_C(0x123456789ABCDEF0);
    training->result_init(&future_training_result.known);
    CHECK(future_training_result.known.size == sizeof(future_training_result));
    CHECK(future_training_result.known.completed_steps == 0);
    CHECK(future_training_result.future_tail == UINT64_C(0x123456789ABCDEF0));
    CHECK(training->run(&training_config, &training_callbacks, &training_result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "dataset_dir") != NULL);

    training_callbacks.load_audio = test_training_audio_loader;
    CHECK(training->run(&training_config, &training_callbacks, &training_result, &error)
          == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(strstr(error.message, "release_audio") != NULL);

    /* Context creation semantics that a frontend can observe. These are pinned because they are
       easy to "improve" during a refactor and the change is silent: a status a host branches on,
       and the difference between a field being unset and being explicitly empty. */
    sa3_context_config_v1 context_config;
    memset(&context_config, 0, sizeof context_config);
    context_config.size = sizeof context_config;
    api->context_config_init(&context_config);
    context_config.models_dir = "/nonexistent-sa3-models-for-the-contract-test";
    sa3_context* context = NULL;

    /* An unresolvable model set is a MODEL_ERROR, not an IO_ERROR. */
    CHECK(api->context_create(&context_config, &context, &error) == SA3_STATUS_MODEL_ERROR_V1);
    CHECK(context == NULL);
    CHECK(strstr(error.message, "stable-audio-3-medium-") != NULL);

    /* NULL means unset and falls back to the documented default; an empty string does NOT. It is
       passed through as written, so it fails rather than quietly selecting "medium". */
    context_config.variant = "";
    CHECK(api->context_create(&context_config, &context, &error) == SA3_STATUS_MODEL_ERROR_V1);
    CHECK(context == NULL);
    CHECK(strstr(error.message, "stable-audio-3--") != NULL);
    CHECK(strstr(error.message, "stable-audio-3-medium-") == NULL);

    /* SAT variants route by name. A missing set is a MODEL_ERROR naming the SAT file, or, in a
       libsa3 built without SA3_BUILD_SAT, a MODEL_ERROR that says so. */
    context_config.variant = "foundation-1.2-keybeds";
    CHECK(api->context_create(&context_config, &context, &error) == SA3_STATUS_MODEL_ERROR_V1);
    CHECK(context == NULL);
    CHECK(strstr(error.message, "foundation-1.2-keybeds-dit-1.1B-v1.0-F16.gguf") != NULL ||
          strstr(error.message, "SA3_BUILD_SAT") != NULL);
    CHECK(strstr(error.message, "stable-audio-3-") == NULL);

    context_config.cpu_threads = -1;
    CHECK(api->context_create(&context_config, &context, &error) == SA3_STATUS_INVALID_ARGUMENT_V1);
    CHECK(context == NULL);

    puts("libsa3 V1 C ABI contract passed");
    return 0;
}
