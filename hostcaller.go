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
	"fmt"
	"unsafe"
)

type cgoHostCaller struct{}

// Call forwards a JSON RPC request to the Oblikovati host and returns its reply.
//
//	reply, err := (cgoHostCaller{}).Call(wire.MethodDocumentsList, nil)
func (cgoHostCaller) Call(method string, req []byte) ([]byte, error) {
	call, freeFn, ok := acquireHostCallbacks()
	if !ok {
		return nil, fmt.Errorf("generative: host not connected for method %q (expected active ObkHostCall)", method)
	}
	defer rpcWG.Done()
	return invokeHostC(call, freeFn, method, req)
}

func acquireHostCallbacks() (C.ObkHostCall, C.ObkHostFree, bool) {
	mu.Lock()
	defer mu.Unlock()
	if hostCall == nil {
		return nil, nil, false
	}
	rpcWG.Add(1)
	return hostCall, hostFree, true
}

func invokeHostC(call C.ObkHostCall, freeFn C.ObkHostFree, method string, req []byte) ([]byte, error) {
	cMethod := C.CString(method)
	defer C.free(unsafe.Pointer(cMethod))
	var reqPtr *C.uint8_t
	if len(req) > 0 {
		reqPtr = (*C.uint8_t)(unsafe.Pointer(&req[0]))
	}
	var resp *C.uint8_t
	var respLen C.int
	rc := C.host_call(call, cMethod, reqPtr, C.int(len(req)), &resp, &respLen)
	return decodeHostResp(method, rc, resp, respLen, freeFn)
}

func decodeHostResp(method string, rc C.int, resp *C.uint8_t, respLen C.int, freeFn C.ObkHostFree) ([]byte, error) {
	if resp == nil {
		if rc == C.OBK_OK {
			return []byte{}, nil
		}
		return nil, fmt.Errorf("generative: host call %q failed with rc=%d and empty payload (expected OBK_OK=0)", method, int(rc))
	}
	out := C.GoBytes(unsafe.Pointer(resp), respLen)
	if freeFn != nil {
		C.host_free(freeFn, resp)
	}
	if rc != C.OBK_OK {
		return nil, fmt.Errorf("generative: host call %q failed (rc=%d): %s", method, int(rc), string(out))
	}
	return out, nil
}
