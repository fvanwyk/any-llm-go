package openai

// Tests for three fork additions that reach the wire or the usage totals:
// prompt_cache_key (both request paths), explicit reasoning_effort "none", and
// cached prompt tokens on the Chat Completions path.

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3"
	"github.com/stretchr/testify/require"

	"github.com/mozilla-ai/any-llm-go/providers"
)

const (
	testPathChatCompletions = "/v1/chat/completions"
	testPathResponses       = "/v1/responses"
	testWireFieldCacheKey   = "prompt_cache_key"
	testWireFieldEffort     = "reasoning_effort"

	testChatCompletionJSON = `{"id":"c","object":"chat.completion","created":1,"model":"m",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`
	testResponsesJSON = `{"id":"resp_1","created_at":1,"model":"m","status":"completed","output":[]}`
)

// testWireRequest is the request a test server received.
type testWireRequest struct {
	Body map[string]any
	Path string
}

// testWireRoundTrip sends params through a provider pointed at a test server
// and returns the one request that server received. stream selects
// CompletionStream over Completion. responsesRouting sets
// UseResponsesAPIForReasoningTools, as the OpenAI platform provider does.
func testWireRoundTrip(
	t *testing.T,
	responsesRouting bool,
	stream bool,
	params providers.CompletionParams,
) testWireRequest {
	t.Helper()

	received := make(chan testWireRequest, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		received <- testWireRequest{Body: body, Path: r.URL.Path}

		if stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: [DONE]\n\n")) // The body is all these tests read.
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/responses") {
			_, _ = w.Write([]byte(testResponsesJSON))
			return
		}
		_, _ = w.Write([]byte(testChatCompletionJSON))
	}))
	t.Cleanup(srv.Close)

	provider, err := NewCompatible(CompatibleConfig{
		Name:                             "test-provider",
		DefaultAPIKey:                    "test-key",
		DefaultBaseURL:                   srv.URL + "/v1",
		UseResponsesAPIForReasoningTools: responsesRouting,
	})
	require.NoError(t, err)

	if stream {
		chunks, errs := provider.CompletionStream(context.Background(), params)
		// Drain both channels; the request body is all this helper reads.
		for range chunks {
		}
		t.Logf("stream ended: %v", <-errs)
	} else {
		_, err = provider.Completion(context.Background(), params)
		require.NoError(t, err)
	}

	select {
	case got := <-received:
		return got
	default:
		t.Fatal("test server received no request")
		return testWireRequest{}
	}
}

func testWireParams() providers.CompletionParams {
	return providers.CompletionParams{
		Model:    "test-model",
		Messages: []providers.Message{{Role: providers.RoleUser, Content: "hi"}},
	}
}

func testWireTools() []providers.Tool {
	return []providers.Tool{{Type: "function", Function: providers.Function{Name: "noop"}}}
}

// TestPromptCacheKeyOnTheWire verifies Extra["openai_prompt_cache_key"] reaches
// the request body on both the Chat Completions and the Responses path, and is
// left out when absent, empty or not a string.
func TestPromptCacheKeyOnTheWire(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name     string
		effort   providers.ReasoningEffort
		tools    []providers.Tool
		extra    map[string]any
		wantPath string
		wantKey  any // nil means the field must be absent.
	}{
		{
			name:     "chat completions with key",
			extra:    map[string]any{extraKeyOpenAIPromptCacheKey: "tenant-7"},
			wantPath: testPathChatCompletions,
			wantKey:  "tenant-7",
		},
		{
			name:     "responses with key",
			effort:   providers.ReasoningEffortHigh,
			tools:    testWireTools(),
			extra:    map[string]any{extraKeyOpenAIPromptCacheKey: "tenant-7"},
			wantPath: testPathResponses,
			wantKey:  "tenant-7",
		},
		{
			name:     "chat completions without Extra",
			wantPath: testPathChatCompletions,
		},
		{
			name:     "responses without Extra",
			effort:   providers.ReasoningEffortHigh,
			tools:    testWireTools(),
			wantPath: testPathResponses,
		},
		{
			name:     "chat completions with empty key",
			extra:    map[string]any{extraKeyOpenAIPromptCacheKey: ""},
			wantPath: testPathChatCompletions,
		},
		{
			name:     "responses with non-string key",
			effort:   providers.ReasoningEffortHigh,
			tools:    testWireTools(),
			extra:    map[string]any{extraKeyOpenAIPromptCacheKey: 42},
			wantPath: testPathResponses,
		},
	}

	for _, tc := range cases {
		for _, stream := range []bool{false, true} {
			name := tc.name + " completion"
			if stream {
				name = tc.name + " stream"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				params := testWireParams()
				params.ReasoningEffort = tc.effort
				params.Tools = tc.tools
				params.Extra = tc.extra

				got := testWireRoundTrip(t, true, stream, params)

				require.Equal(t, tc.wantPath, got.Path)
				if tc.wantKey == nil {
					require.NotContains(t, got.Body, testWireFieldCacheKey)
					return
				}
				require.Equal(t, tc.wantKey, got.Body[testWireFieldCacheKey])
			})
		}
	}
}

// TestExplicitNoneEffortOnTheWire verifies reasoning_effort:"none" is sent on
// the Chat Completions path only when the provider routes reasoning tools to
// the Responses API (the OpenAI platform), tools are present, and the caller
// asked for none. Every other combination keeps the field off the wire.
func TestExplicitNoneEffortOnTheWire(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name             string
		responsesRouting bool
		effort           providers.ReasoningEffort
		tools            []providers.Tool
		wantEffort       any // nil means the field must be absent.
	}{
		{
			name:             "openai platform, tools, none",
			responsesRouting: true,
			effort:           providers.ReasoningEffortNone,
			tools:            testWireTools(),
			wantEffort:       string(providers.ReasoningEffortNone),
		},
		{
			name:             "openai platform, no tools, none",
			responsesRouting: true,
			effort:           providers.ReasoningEffortNone,
		},
		{
			name:             "openai platform, tools, no effort",
			responsesRouting: true,
			tools:            testWireTools(),
		},
		{
			name:   "compatible endpoint, tools, none",
			effort: providers.ReasoningEffortNone,
			tools:  testWireTools(),
		},
	}

	for _, tc := range cases {
		for _, stream := range []bool{false, true} {
			name := tc.name + " completion"
			if stream {
				name = tc.name + " stream"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				params := testWireParams()
				params.ReasoningEffort = tc.effort
				params.Tools = tc.tools

				got := testWireRoundTrip(t, tc.responsesRouting, stream, params)

				require.Equal(t, testPathChatCompletions, got.Path)
				if tc.wantEffort == nil {
					require.NotContains(t, got.Body, testWireFieldEffort)
					return
				}
				require.Equal(t, tc.wantEffort, got.Body[testWireFieldEffort])
			})
		}
	}
}

// TestChatCompletionsCachedPromptTokens verifies convertResponse and
// convertChunk copy usage.prompt_tokens_details.cached_tokens to
// Usage.CachedPromptTokens, and leave it zero when the server reports none.
func TestChatCompletionsCachedPromptTokens(t *testing.T) {
	t.Parallel()

	const (
		usageCached = `"usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,` +
			`"prompt_tokens_details":{"cached_tokens":64}}`
		usageUncached = `"usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105}`
	)

	cases := []struct {
		name       string
		usage      string
		wantCached int
	}{
		{"cached tokens reported", usageCached, 64},
		{"no cached tokens reported", usageUncached, 0},
	}

	for _, tc := range cases {
		t.Run(tc.name+" response", func(t *testing.T) {
			t.Parallel()

			var resp openai.ChatCompletion
			raw := `{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[],` + tc.usage + `}`
			require.NoError(t, json.Unmarshal([]byte(raw), &resp))

			got := convertResponse(&resp)

			require.NotNil(t, got.Usage)
			require.Equal(t, 100, got.Usage.PromptTokens)
			require.Equal(t, tc.wantCached, got.Usage.CachedPromptTokens)
		})

		t.Run(tc.name+" chunk", func(t *testing.T) {
			t.Parallel()

			var chunk openai.ChatCompletionChunk
			raw := `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],` + tc.usage + `}`
			require.NoError(t, json.Unmarshal([]byte(raw), &chunk))

			got := convertChunk(&chunk)

			require.NotNil(t, got.Usage)
			require.Equal(t, 100, got.Usage.PromptTokens)
			require.Equal(t, tc.wantCached, got.Usage.CachedPromptTokens)
		})
	}
}
