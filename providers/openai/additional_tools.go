package openai

import (
	"fmt"
	"slices"

	"github.com/mozilla-ai/any-llm-go/providers"
)

// allowedToolsMode returns the effective mode of an allowed-tools restriction;
// an empty mode means auto.
func allowedToolsMode(allowed *providers.ToolChoiceAllowedTools) string {
	if allowed.Mode == "" {
		return providers.ToolChoiceModeAuto
	}
	return allowed.Mode
}

// flattenTools returns the tools a Chat Completions request declares. That API
// has no additional_tools item, so each message's AdditionalTools are appended
// to params.Tools (a name already declared is skipped) and, when the tool
// choice sets AllowedTools, the list is cut down to the allowed names. With
// neither field set it returns params.Tools unchanged.
func flattenTools(params providers.CompletionParams) []providers.Tool {
	declaredTools := params.Tools
	if hasAdditionalTools(params.Messages) {
		declaredTools = appendAdditionalTools(params.Tools, params.Messages)
	}

	toolChoice, isToolChoice := params.ToolChoice.(providers.ToolChoice)
	if !isToolChoice || toolChoice.AllowedTools == nil {
		return declaredTools
	}

	allowedNames := make(map[string]bool, len(toolChoice.AllowedTools.Tools))
	for _, allowedTool := range toolChoice.AllowedTools.Tools {
		allowedNames[allowedTool.Name] = true
	}
	allowedDeclaredTools := make([]providers.Tool, 0, len(declaredTools))
	for _, tool := range declaredTools {
		if allowedNames[tool.Function.Name] {
			allowedDeclaredTools = append(allowedDeclaredTools, tool)
		}
	}
	return allowedDeclaredTools
}

// appendAdditionalTools returns a copy of tools followed by every message's
// AdditionalTools whose name is not declared yet, in message order.
func appendAdditionalTools(tools []providers.Tool, messages []providers.Message) []providers.Tool {
	merged := slices.Clone(tools)
	declaredNames := make(map[string]bool, len(tools))
	for _, tool := range tools {
		declaredNames[tool.Function.Name] = true
	}
	for _, msg := range messages {
		for _, additionalTool := range msg.AdditionalTools {
			if declaredNames[additionalTool.Function.Name] {
				continue
			}
			declaredNames[additionalTool.Function.Name] = true
			merged = append(merged, additionalTool)
		}
	}
	return merged
}

// hasAdditionalTools reports whether any message carries AdditionalTools.
func hasAdditionalTools(messages []providers.Message) bool {
	return slices.ContainsFunc(messages, func(msg providers.Message) bool {
		return len(msg.AdditionalTools) > 0
	})
}

// hasDeclaredTools reports whether the request declares any tool, whether in
// Tools or in a message's AdditionalTools.
func hasDeclaredTools(params providers.CompletionParams) bool {
	return len(params.Tools) > 0 || hasAdditionalTools(params.Messages)
}

// validateToolChoice rejects an allowed-tools restriction the providers cannot
// represent, rather than guessing: one combined with a forced function, with
// an unknown mode, or naming no tool.
func validateToolChoice(choice any) error {
	toolChoice, isToolChoice := choice.(providers.ToolChoice)
	if !isToolChoice || toolChoice.AllowedTools == nil {
		return nil
	}

	allowed := toolChoice.AllowedTools
	if toolChoice.Function != nil {
		return fmt.Errorf("tool choice sets both function and allowed_tools")
	}
	switch allowed.Mode {
	case "", providers.ToolChoiceModeAuto, providers.ToolChoiceModeRequired:
	default:
		return fmt.Errorf("unknown allowed_tools mode: %q", allowed.Mode)
	}
	if len(allowed.Tools) == 0 {
		return fmt.Errorf("allowed_tools must name at least one tool")
	}
	for _, allowedTool := range allowed.Tools {
		if allowedTool.Name == "" {
			return fmt.Errorf("allowed_tools entry has no name")
		}
	}
	return nil
}
