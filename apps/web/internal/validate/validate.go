// Package validate defines request input schemas and shape validation.
package validate

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"sort"
	"strings"
)

// Validator is implemented by every request input struct.
type Validator interface {
	Validate() error
}

// Error is a validation failure keyed by field name.
type Error struct {
	Fields map[string]string
}

func (err *Error) Error() string {
	keys := make([]string, 0, len(err.Fields))
	for key := range err.Fields {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for index, key := range keys {
		parts[index] = key + ": " + err.Fields[key]
	}
	return "invalid input: " + strings.Join(parts, ", ")
}

// Fields collects per-field validation messages.
type Fields map[string]string

// Add records message under field when invalid is true.
func (fields Fields) Add(invalid bool, field, message string) {
	if invalid {
		fields[field] = message
	}
}

// Err returns an *Error when any field failed validation, or nil otherwise.
func (fields Fields) Err() error {
	if len(fields) == 0 {
		return nil
	}
	return &Error{Fields: fields}
}

// Decode decodes one JSON object into Value and runs its Validate method.
func Decode[Value any, Pointer interface {
	*Value
	Validator
}](reader io.Reader) (Value, error) {
	var value Value
	return value, DecodeInto(reader, Pointer(&value))
}

// DecodeInto decodes one JSON object into target, rejecting unknown fields and trailing data.
func DecodeInto(reader io.Reader, target Validator) error {
	body, err := io.ReadAll(reader)
	if err != nil {
		return &Error{Fields: map[string]string{"body": "could not be read"}}
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return &Error{Fields: map[string]string{"body": jsonMessage(err)}}
	}
	if decoder.More() {
		return &Error{Fields: map[string]string{"body": "must be a single JSON object"}}
	}
	return target.Validate()
}

func jsonMessage(err error) string {
	var typeErr *json.UnmarshalTypeError
	switch {
	case errors.Is(err, io.EOF):
		return "is empty"
	case errors.As(err, &typeErr):
		if typeErr.Field == "" {
			return "a field must be " + jsonType(typeErr.Type)
		}
		return fmt.Sprintf("%s must be %s", typeErr.Field, jsonType(typeErr.Type))
	case strings.HasPrefix(err.Error(), "json: unknown field"):
		return strings.TrimPrefix(err.Error(), "json: ")
	default:
		return "must be valid JSON"
	}
}

func jsonType(kind reflect.Type) string {
	for kind.Kind() == reflect.Pointer {
		kind = kind.Elem()
	}
	switch kind.Kind() {
	case reflect.String:
		return "a string"
	case reflect.Bool:
		return "a boolean"
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return "an integer"
	case reflect.Float32, reflect.Float64:
		return "a number"
	case reflect.Slice, reflect.Array:
		return "an array"
	default:
		return "an object"
	}
}
