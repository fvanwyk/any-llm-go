package openai

// Tests for Message.AdditionalTools and ToolChoice.AllowedTools: the
// additional_tools input item and allowed_tools tool choice on the Responses
// API, the flattening onto the Chat Completions tools list, and the guarantee
// that requests which set neither field are unchanged.

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mozilla-ai/any-llm-go/providers"
)

const (
	testInputItemAdditionalTools = "additional_tools"
	testWireFieldInput           = "input"
	testWireFieldMessages        = "messages"
	testWireFieldTools           = "tools"
	testWireFieldToolChoice      = "tool_choice"
	testToolChoiceAllowedTools   = "allowed_tools"
)

// testNamedTool returns a function tool with the given name and a small schema.
func testNamedTool(name string) providers.Tool {
	return providers.Tool{Type: toolTypeFunction, Function: providers.Function{
		Name:        name,
		Description: "does " + name,
		Parameters:  map[string]any{"type": "object"},
	}}
}

// testAllowedTools builds an allowed-tools tool choice over the named functions.
func testAllowedTools(mode string, names ...string) providers.ToolChoice {
	entries := make([]providers.ToolChoiceFunction, 0, len(names))
	for _, name := range names {
		entries = append(entries, providers.ToolChoiceFunction{Name: name})
	}
	return providers.ToolChoice{
		Type:         testToolChoiceAllowedTools,
		AllowedTools: &providers.ToolChoiceAllowedTools{Mode: mode, Tools: entries},
	}
}

// testDiscoveryMessages is a conversation in which a discovery tool result
// activates one extra tool: system → user → assistant call → tool result (with
// the extra tool) → user.
func testDiscoveryMessages() []providers.Message {
	return []providers.Message{
		{Role: providers.RoleSystem, Content: "be helpful"},
		{Role: providers.RoleUser, Content: "find a tool"},
		{Role: providers.RoleAssistant, ToolCalls: []providers.ToolCall{{
			ID: "call_1", Type: toolTypeFunction,
			Function: providers.FunctionCall{Name: "tool_search", Arguments: "{}"},
		}}},
		{
			Role: providers.RoleTool, ToolCallID: "call_1", Content: "found it",
			AdditionalTools: []providers.Tool{testNamedTool("draw_chart")},
		},
		{Role: providers.RoleUser, Content: "go on"},
	}
}

// testWireItemKinds summarises Responses input items as "message:<role>",
// "function_call:<call_id>", "function_call_output:<call_id>" or the bare type.
func testWireItemKinds(t *testing.T, input []any) []string {
	t.Helper()

	kinds := make([]string, 0, len(input))
	for _, raw := range input {
		item, ok := raw.(map[string]any)
		require.True(t, ok, "input item is not an object: %v", raw)
		itemType, _ := item["type"].(string)
		role, _ := item["role"].(string)
		callID, _ := item["call_id"].(string)
		switch itemType {
		case "", outputItemTypeMessage:
			kinds = append(kinds, outputItemTypeMessage+":"+role)
		case outputItemTypeFunctionCall, inputItemTypeFunctionCallOutput:
			kinds = append(kinds, itemType+":"+callID)
		default:
			kinds = append(kinds, itemType)
		}
	}
	return kinds
}

// testResponsesWire marshals the Responses request for params to a generic map.
func testResponsesWire(t *testing.T, params providers.CompletionParams) map[string]any {
	t.Helper()

	raw, err := json.Marshal(convertResponsesParams(params))
	require.NoError(t, err)
	var wire map[string]any
	require.NoError(t, json.Unmarshal(raw, &wire))
	return wire
}

// TestConvertResponsesInputAdditionalTools verifies a message's AdditionalTools
// become one additional_tools item directly after that message's own items.
func TestConvertResponsesInputAdditionalTools(t *testing.T) {
	t.Parallel()

	wire := testResponsesWire(t, providers.CompletionParams{
		Model:    "gpt-5.6-luna",
		Messages: testDiscoveryMessages(),
		Tools:    []providers.Tool{testNamedTool("tool_search")},
	})

	input, _ := wire[testWireFieldInput].([]any)
	require.Equal(t, []string{
		"message:system",
		"message:user",
		outputItemTypeFunctionCall + ":call_1",
		inputItemTypeFunctionCallOutput + ":call_1",
		testInputItemAdditionalTools,
		"message:user",
	}, testWireItemKinds(t, input))

	require.Equal(t, map[string]any{
		"type": testInputItemAdditionalTools,
		"role": "developer",
		"tools": []any{map[string]any{
			"type":        toolTypeFunction,
			"name":        "draw_chart",
			"description": "does draw_chart",
			"parameters":  map[string]any{"type": "object"},
			"strict":      false,
		}},
	}, input[4])

	tools, _ := wire[testWireFieldTools].([]any)
	require.Len(t, tools, 1, "AdditionalTools must not reach the request's tools list")
}

// TestConvertResponsesInputAdditionalToolsPlacement verifies the item follows
// the message that carries it for every role, and precedes images re-attached
// after a run of tool results.
func TestConvertResponsesInputAdditionalToolsPlacement(t *testing.T) {
	t.Parallel()

	extra := []providers.Tool{testNamedTool("extra")}
	cases := []struct {
		name     string
		messages []providers.Message
		want     []string
	}{
		{
			name: "user message",
			messages: []providers.Message{
				{Role: providers.RoleUser, Content: "hi", AdditionalTools: extra},
				{Role: providers.RoleUser, Content: "again"},
			},
			want: []string{"message:user", testInputItemAdditionalTools, "message:user"},
		},
		{
			name: "assistant text",
			messages: []providers.Message{
				{Role: providers.RoleAssistant, Content: "ok", AdditionalTools: extra},
			},
			want: []string{"message:assistant", testInputItemAdditionalTools},
		},
		{
			name: "tool result with an image",
			messages: []providers.Message{
				{
					Role:            providers.RoleTool,
					ToolCallID:      "call_a",
					AdditionalTools: extra,
					Content: []providers.ContentPart{
						{Type: contentTypeText, Text: "rendered"},
						{Type: contentTypeImageURL, ImageURL: &providers.ImageURL{URL: "data:image/png;base64,AAAA"}},
					},
				},
				{Role: providers.RoleUser, Content: "next"},
			},
			want: []string{
				inputItemTypeFunctionCallOutput + ":call_a",
				testInputItemAdditionalTools,
				"message:user", // images re-attached after the tool-result run
				"message:user",
			},
		},
		{
			name: "no additional tools",
			messages: []providers.Message{
				{Role: providers.RoleUser, Content: "hi"},
			},
			want: []string{"message:user"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			raw, err := json.Marshal(convertResponsesInput(tc.messages))
			require.NoError(t, err)
			var input []any
			require.NoError(t, json.Unmarshal(raw, &input))

			require.Equal(t, tc.want, testWireItemKinds(t, input), "%s", raw)
		})
	}
}

// TestConvertResponsesToolChoiceAllowedTools verifies an AllowedTools choice
// serialises as {"type":"allowed_tools","mode":…,"tools":[{"type":"function","name":…}]}
// and that the other tool choices keep their shapes.
func TestConvertResponsesToolChoiceAllowedTools(t *testing.T) {
	t.Parallel()

	functionEntry := func(name string) any {
		return map[string]any{"type": toolTypeFunction, "name": name}
	}
	cases := []struct {
		name   string
		choice any
		want   any
	}{
		{
			name:   "auto mode",
			choice: testAllowedTools(providers.ToolChoiceModeAuto, "tool_search", "draw_chart"),
			want: map[string]any{
				"type":  testToolChoiceAllowedTools,
				"mode":  providers.ToolChoiceModeAuto,
				"tools": []any{functionEntry("tool_search"), functionEntry("draw_chart")},
			},
		},
		{
			name:   "empty mode means auto",
			choice: testAllowedTools("", "tool_search"),
			want: map[string]any{
				"type":  testToolChoiceAllowedTools,
				"mode":  providers.ToolChoiceModeAuto,
				"tools": []any{functionEntry("tool_search")},
			},
		},
		{
			name:   "required mode",
			choice: testAllowedTools(providers.ToolChoiceModeRequired, "tool_search"),
			want: map[string]any{
				"type":  testToolChoiceAllowedTools,
				"mode":  providers.ToolChoiceModeRequired,
				"tools": []any{functionEntry("tool_search")},
			},
		},
		{
			name: "forced function is unchanged",
			choice: providers.ToolChoice{
				Type:     toolTypeFunction,
				Function: &providers.ToolChoiceFunction{Name: "tool_search"},
			},
			want: map[string]any{"type": toolTypeFunction, "name": "tool_search"},
		},
		{name: "string is unchanged", choice: providers.ToolChoiceModeRequired, want: providers.ToolChoiceModeRequired},
		{
			name:   "empty ToolChoice falls back to auto",
			choice: providers.ToolChoice{},
			want:   providers.ToolChoiceModeAuto,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			raw, err := json.Marshal(convertResponsesToolChoice(tc.choice))
			require.NoError(t, err)
			var got any
			require.NoError(t, json.Unmarshal(raw, &got))

			require.Equal(t, tc.want, got, "%s", raw)
		})
	}
}

// TestResponsesRequestWithoutNewFieldsIsUnchanged verifies a request that sets
// neither new field carries no additional_tools item and no allowed_tools choice.
func TestResponsesRequestWithoutNewFieldsIsUnchanged(t *testing.T) {
	t.Parallel()

	wire := testResponsesWire(t, providers.CompletionParams{
		Model:      "gpt-5.6-luna",
		Messages:   []providers.Message{{Role: providers.RoleUser, Content: "hi"}},
		Tools:      []providers.Tool{testNamedTool("tool_search")},
		ToolChoice: providers.ToolChoiceModeAuto,
	})

	input, _ := wire[testWireFieldInput].([]any)
	require.Equal(t, []string{"message:user"}, testWireItemKinds(t, input))
	require.Equal(t, providers.ToolChoiceModeAuto, wire[testWireFieldToolChoice])
}

// TestAdditionalToolsOnTheResponsesWire sends a discovery conversation through
// the provider on the Responses route and checks the request body: the tools
// list holds only the declared tools, the item sits after the discovery output,
// and the allowed_tools choice names every callable tool.
func TestAdditionalToolsOnTheResponsesWire(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		tools []providers.Tool
	}{
		{name: "with declared tools", tools: []providers.Tool{testNamedTool("tool_search")}},
		// A request whose only tools are additional ones must still use the
		// Responses route when reasoning is on.
		{name: "additional tools only", tools: nil},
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
				params.Messages = testDiscoveryMessages()
				params.Tools = tc.tools
				params.ReasoningEffort = providers.ReasoningEffortHigh
				params.ToolChoice = testAllowedTools(providers.ToolChoiceModeAuto, "tool_search", "draw_chart")

				got := testWireRoundTrip(t, true, stream, params)

				require.Equal(t, testPathResponses, got.Path)
				input, _ := got.Body[testWireFieldInput].([]any)
				require.Equal(t, []string{
					"message:system",
					"message:user",
					outputItemTypeFunctionCall + ":call_1",
					inputItemTypeFunctionCallOutput + ":call_1",
					testInputItemAdditionalTools,
					"message:user",
				}, testWireItemKinds(t, input))

				choice, _ := got.Body[testWireFieldToolChoice].(map[string]any)
				require.Equal(t, testToolChoiceAllowedTools, choice["type"])
				require.Equal(t, providers.ToolChoiceModeAuto, choice["mode"])
				require.Len(t, choice["tools"], 2)

				if tc.tools == nil {
					require.NotContains(t, got.Body, testWireFieldTools)
					return
				}
				require.Len(t, got.Body[testWireFieldTools], 1)
			})
		}
	}
}

// TestAdditionalToolsFlattenOnChatCompletions verifies the Chat Completions
// route sends no additional_tools item: it appends the extra tools to tools,
// filters by AllowedTools, and sends the mode as the tool choice. The body must
// equal the one today's callers get by passing the final tool list directly.
func TestAdditionalToolsFlattenOnChatCompletions(t *testing.T) {
	t.Parallel()

	bootstrap := []providers.Tool{testNamedTool("tool_search"), testNamedTool("load_skill")}
	cases := []struct {
		name       string
		toolChoice any
		wantTools  []providers.Tool
		wantChoice any
	}{
		{
			name:       "no restriction appends every extra tool",
			wantTools:  []providers.Tool{bootstrap[0], bootstrap[1], testNamedTool("draw_chart")},
			wantChoice: nil,
		},
		{
			name:       "allowed tools filter the list and send the mode",
			toolChoice: testAllowedTools(providers.ToolChoiceModeAuto, "tool_search", "draw_chart"),
			wantTools:  []providers.Tool{bootstrap[0], testNamedTool("draw_chart")},
			wantChoice: providers.ToolChoiceModeAuto,
		},
		{
			name:       "an evicted extra tool is filtered out",
			toolChoice: testAllowedTools(providers.ToolChoiceModeRequired, "tool_search"),
			wantTools:  []providers.Tool{bootstrap[0]},
			wantChoice: providers.ToolChoiceModeRequired,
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
				params.Messages = testDiscoveryMessages()
				params.Tools = bootstrap
				params.ToolChoice = tc.toolChoice

				// Today's request: the same conversation, the final tool list
				// passed directly, and the item's carrier message left as it is.
				today := testWireParams()
				today.Messages = testDiscoveryMessages()
				for i := range today.Messages {
					today.Messages[i].AdditionalTools = nil
				}
				today.Tools = tc.wantTools
				today.ToolChoice = tc.wantChoice

				flattened := testWireRoundTrip(t, true, stream, params)
				want := testWireRoundTrip(t, true, stream, today)

				require.Equal(t, testPathChatCompletions, flattened.Path)
				require.Equal(t, want.Body, flattened.Body)
				require.NotContains(t, flattened.Body, testInputItemAdditionalTools)
				messages, _ := flattened.Body[testWireFieldMessages].([]any)
				require.Len(t, messages, len(testDiscoveryMessages()))
			})
		}
	}
}

// TestFlattenToolsWithoutNewFields verifies flattenTools hands back the
// caller's slice untouched when neither new field is set, duplicates included.
func TestFlattenToolsWithoutNewFields(t *testing.T) {
	t.Parallel()

	duplicated := []providers.Tool{testNamedTool("a"), testNamedTool("a")}
	got := flattenTools(providers.CompletionParams{
		Messages:   []providers.Message{{Role: providers.RoleUser, Content: "hi"}},
		Tools:      duplicated,
		ToolChoice: providers.ToolChoiceModeAuto,
	})

	require.Equal(t, duplicated, got)
}

// TestFlattenToolsSkipsDeclaredNames verifies an additional tool whose name is
// already declared is not appended a second time, and that flattening never
// mutates the caller's Tools slice.
func TestFlattenToolsSkipsDeclaredNames(t *testing.T) {
	t.Parallel()

	declared := make([]providers.Tool, 1, 8) // Spare capacity: an in-place append would leak into declared.
	declared[0] = testNamedTool("a")
	got := flattenTools(providers.CompletionParams{
		Tools: declared,
		Messages: []providers.Message{
			{Role: providers.RoleTool, AdditionalTools: []providers.Tool{testNamedTool("a"), testNamedTool("b")}},
			{Role: providers.RoleTool, AdditionalTools: []providers.Tool{testNamedTool("b"), testNamedTool("c")}},
		},
	})

	names := make([]string, 0, len(got))
	for _, tool := range got {
		names = append(names, tool.Function.Name)
	}
	require.Equal(t, []string{"a", "b", "c"}, names)
	require.Len(t, declared, 1)
	require.Empty(t, declared[:cap(declared)][1].Function.Name)
}

// TestValidateToolChoiceAllowedTools verifies the allowed-tools restrictions
// the providers reject, on both routes, before any request is sent.
func TestValidateToolChoiceAllowedTools(t *testing.T) {
	t.Parallel()

	function := &providers.ToolChoiceFunction{Name: "tool_search"}
	cases := []struct {
		name    string
		choice  any
		wantErr string // Empty means valid.
	}{
		{name: "valid auto", choice: testAllowedTools(providers.ToolChoiceModeAuto, "a")},
		{name: "valid required", choice: testAllowedTools(providers.ToolChoiceModeRequired, "a")},
		{name: "valid empty mode", choice: testAllowedTools("", "a")},
		{name: "no tool choice", choice: nil},
		{name: "string tool choice", choice: providers.ToolChoiceModeRequired},
		{name: "forced function", choice: providers.ToolChoice{Function: function}},
		{
			name: "function and allowed tools",
			choice: providers.ToolChoice{
				Function:     function,
				AllowedTools: &providers.ToolChoiceAllowedTools{Tools: []providers.ToolChoiceFunction{{Name: "a"}}},
			},
			wantErr: "both function and allowed_tools",
		},
		{
			name:    "unknown mode",
			choice:  testAllowedTools("sometimes", "a"),
			wantErr: `unknown allowed_tools mode: "sometimes"`,
		},
		{name: "no tools", choice: testAllowedTools(providers.ToolChoiceModeAuto), wantErr: "at least one tool"},
		{name: "unnamed tool", choice: testAllowedTools(providers.ToolChoiceModeAuto, "a", ""), wantErr: "has no name"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			err := validateCompletionParams(providers.CompletionParams{
				Model:      "m",
				Messages:   []providers.Message{{Role: providers.RoleUser, Content: "hi"}},
				ToolChoice: tc.choice,
			})

			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}
