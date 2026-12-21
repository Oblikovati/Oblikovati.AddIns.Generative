//go:build cgo

// SPDX-License-Identifier: Apache-2.0

// Command oblikovati-generative is built as a c-shared library (.so/.dll/.dylib)
// and loaded by the Oblikovati host at runtime. It implements the C ABI in
// oblikovati_addin.h (vendored from oblikovati.org/api via `make sync-header`).
package main

/*
#cgo CFLAGS: -I${SRCDIR}/include -DOBK_BUILDING_ADDIN
#include <stdlib.h>
#include <stdint.h>
#include "oblikovati_addin.h"
*/
import "C"
import (
	"os"
	"sync"
	"unsafe"

	"oblikovati.org/api"
	"oblikovati.org/generative/generative/meta"
)

var (
	idC     = C.CString(meta.AddInID)
	manC    = C.CString(manifestJSON)
	session = newAddInSession(os.Stderr)

	mu       sync.Mutex
	rpcWG    sync.WaitGroup
	hostCall C.ObkHostCall
	hostFree C.ObkHostFree
)

// ObkAddInId returns the reverse-DNS add-in identifier owned by the library.
//
//	const char* id = ObkAddInId();
//
//export ObkAddInId
func ObkAddInId() *C.char { return idC }

// ObkAddInManifest returns the embedded manifest JSON string for host discovery.
//
//	const char* manifest = ObkAddInManifest();
//
//export ObkAddInManifest
func ObkAddInManifest() *C.char { return manC }

// ObkAddInApiMajor reports the compiled oblikovati.org/api major version.
//
//	int major = ObkAddInApiMajor();
//
//export ObkAddInApiMajor
func ObkAddInApiMajor() C.int { return C.int(api.Major()) }

// ObkAddInApiMinor reports the compiled oblikovati.org/api minor version.
//
//	int minor = ObkAddInApiMinor();
//
//export ObkAddInApiMinor
func ObkAddInApiMinor() C.int { return C.int(api.Minor()) }

// ObkAddInActivate binds host RPC callbacks and starts workbench setup asynchronously.
//
//	int rc = ObkAddInActivate(hostCallFn, hostFreeFn);
//
//export ObkAddInActivate
func ObkAddInActivate(call C.ObkHostCall, freeFn C.ObkHostFree) C.int {
	mu.Lock()
	hostCall, hostFree = call, freeFn
	mu.Unlock()
	session.activate(cgoHostCaller{})
	return C.OBK_OK
}

// ObkAddInDeactivate shuts down the active engine, joins startup, and drains RPCs.
//
//	int rc = ObkAddInDeactivate();
//
//export ObkAddInDeactivate
func ObkAddInDeactivate() C.int {
	session.deactivate()
	mu.Lock()
	hostCall, hostFree = nil, nil
	mu.Unlock()
	rpcWG.Wait()
	return C.OBK_OK
}

// ObkAddInNotify enqueues one host push-event JSON payload onto the FIFO worker loop.
//
//	int rc = ObkAddInNotify(eventBytes, eventLen);
//
//export ObkAddInNotify
func ObkAddInNotify(ev *C.uint8_t, n C.int) C.int {
	session.notify(C.GoBytes(unsafe.Pointer(ev), n))
	return C.OBK_OK
}

// ObkAddInAutomation dispatches a cross-add-in automation RPC to the active engine.
//
//	int rc = ObkAddInAutomation(method, req, reqLen, &resp, &respLen);
//
//export ObkAddInAutomation
func ObkAddInAutomation(method *C.char, req *C.uint8_t, reqLen C.int, resp **C.uint8_t, respLen *C.int) C.int {
	out, err := session.automation(C.GoString(method), C.GoBytes(unsafe.Pointer(req), reqLen))
	return encodeAutomationCResp(out, err, resp, respLen)
}

func encodeAutomationCResp(out []byte, err error, resp **C.uint8_t, respLen *C.int) C.int {
	if err != nil {
		return writeCResp([]byte(err.Error()), resp, respLen, C.OBK_ERR)
	}
	return writeCResp(out, resp, respLen, C.OBK_OK)
}

func writeCResp(payload []byte, resp **C.uint8_t, respLen *C.int, code C.int) C.int {
	if resp == nil || respLen == nil {
		return code
	}
	if len(payload) == 0 {
		*resp = nil
		*respLen = 0
		return code
	}
	*resp = (*C.uint8_t)(C.CBytes(payload))
	*respLen = C.int(len(payload))
	return code
}

// ObkFree releases a response buffer previously allocated by ObkAddInAutomation.
//
//	ObkFree(respBuf);
//
//export ObkFree
func ObkFree(p *C.uint8_t) { C.free(unsafe.Pointer(p)) }

func main() {
	// Built with -buildmode=c-shared; host invokes exported C-ABI symbols.
}
