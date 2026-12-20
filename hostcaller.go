//go:build cgo

// SPDX-License-Identifier: Apache-2.0

package main

/*
#cgo CFLAGS: -I${SRCDIR}/include -DOBK_BUILDING_ADDIN
#include <stdlib.h>
#include <stdint.h>
#include "oblikovati_addin.h"

static int  host_call(ObkHostCall c, const char* m, const uint8_t* req, int n, uint8_t** resp, int* rl) { return c(m, req, n, resp, rl); }
static void host_free(ObkHostFree f, uint8_t* p) { f(p); }
*/
import "C"
import (
	"errors"
	"unsafe"
)

// cgoHostCaller implements client.Caller over the C-ABI host callbacks stored on
// Activate.
type cgoHostCaller struct{}

// Call forwards a JSON RPC request to the Oblikovati host and returns its reply.
func (cgoHostCaller) Call(method string, req []byte) ([]byte, error) {
	mu.Lock()
	call, freeFn := hostCall, hostFree
	if call == nil {
		mu.Unlock()
		return nil, errors.New("generative: host not connected")
	}
	rpcWG.Add(1)
	mu.Unlock()
	defer rpcWG.Done()

	cMethod := C.CString(method)
	defer C.free(unsafe.Pointer(cMethod))

	var reqPtr *C.uint8_t
	if len(req) > 0 {
		reqPtr = (*C.uint8_t)(unsafe.Pointer(&req[0]))
	}
	var resp *C.uint8_t
	var respLen C.int
	rc := C.host_call(call, cMethod, reqPtr, C.int(len(req)), &resp, &respLen)
	if resp == nil {
		if rc == C.OBK_OK {
			return []byte{}, nil
		}
		return nil, errors.New("generative: host call failed")
	}
	out := C.GoBytes(unsafe.Pointer(resp), respLen)
	if freeFn != nil {
		C.host_free(freeFn, resp)
	}
	if rc != C.OBK_OK {
		return nil, errors.New(string(out))
	}
	return out, nil
}
