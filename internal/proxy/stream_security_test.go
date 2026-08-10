// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package proxy

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

type testServerStream struct {
	ctx context.Context
}

func (s *testServerStream) SetHeader(metadata.MD) error  { return nil }
func (s *testServerStream) SendHeader(metadata.MD) error { return nil }
func (s *testServerStream) SetTrailer(metadata.MD)       {}
func (s *testServerStream) Context() context.Context     { return s.ctx }
func (s *testServerStream) SendMsg(interface{}) error    { return nil }
func (s *testServerStream) RecvMsg(interface{}) error    { return nil }

func TestGrpcStreamAuthInterceptorRejectsBeforeHandler(t *testing.T) {
	paramtable.Init()
	Params.Save(Params.CommonCfg.AuthorizationEnabled.Key, "true")
	defer Params.Reset(Params.CommonCfg.AuthorizationEnabled.Key)

	handlerCalled := false
	interceptor := GrpcStreamAuthInterceptor(AuthenticationInterceptor)
	err := interceptor(nil, &testServerStream{ctx: context.Background()}, &grpc.StreamServerInfo{
		FullMethod: milvuspb.MilvusService_CreateReplicateStream_FullMethodName,
	}, func(interface{}, grpc.ServerStream) error {
		handlerCalled = true
		return nil
	})

	require.Error(t, err)
	assert.False(t, handlerCalled)
}

func TestStreamServerInterceptorRequiresReplicatePrivilegeBeforeHandler(t *testing.T) {
	paramtable.Init()
	Params.Save(Params.CommonCfg.AuthorizationEnabled.Key, "true")
	defer Params.Reset(Params.CommonCfg.AuthorizationEnabled.Key)

	client := &MockMixCoordClientInterface{}
	client.listPolicy = func(ctx context.Context, in *internalpb.ListPolicyRequest) (*internalpb.ListPolicyResponse, error) {
		return &internalpb.ListPolicyResponse{
			Status: merr.Success(),
			UserRoles: []string{
				funcutil.EncodeUserRoleCache("alice", "ordinary"),
				funcutil.EncodeUserRoleCache("replicator", "replication_admin"),
			},
			PolicyInfos: []string{
				funcutil.PolicyForPrivilege("replication_admin", commonpb.ObjectType_Global.String(), "*", commonpb.ObjectPrivilege_PrivilegeUpdateReplicateConfiguration.String(), util.AnyWord),
			},
		}, nil
	}
	require.NoError(t, InitMetaCache(context.Background(), client))

	interceptor := StreamServerInterceptor(StreamPrivilegeInterceptor)

	for _, fullMethod := range []string{
		milvuspb.MilvusService_CreateReplicateStream_FullMethodName,
		milvuspb.MilvusService_DumpMessages_FullMethodName,
	} {
		t.Run(fullMethod+"/denied user never reaches handler", func(t *testing.T) {
			handlerCalled := false
			err := interceptor(nil, &testServerStream{ctx: GetContext(context.Background(), "alice:pwd")}, &grpc.StreamServerInfo{FullMethod: fullMethod}, func(interface{}, grpc.ServerStream) error {
				handlerCalled = true
				return nil
			})
			require.Error(t, err)
			assert.False(t, handlerCalled)
		})

		t.Run(fullMethod+"/granted user reaches handler", func(t *testing.T) {
			handlerCalled := false
			err := interceptor(nil, &testServerStream{ctx: GetContext(context.Background(), "replicator:pwd")}, &grpc.StreamServerInfo{FullMethod: fullMethod}, func(interface{}, grpc.ServerStream) error {
				handlerCalled = true
				return nil
			})
			require.NoError(t, err)
			assert.True(t, handlerCalled)
		})
	}
}

func TestDummyQueryModeIsRejectedBeforeQueryDispatch(t *testing.T) {
	mockey.PatchConvey("Dummy query mode is rejected before Query dispatch", t, func() {
		queryCalled := false
		mockey.Mock((*Proxy).Query).To(func(*Proxy, context.Context, *milvuspb.QueryRequest) (*milvuspb.QueryResults, error) {
			queryCalled = true
			return &milvuspb.QueryResults{Status: merr.Success()}, nil
		}).Build()

		node := &Proxy{}
		resp, err := node.Dummy(context.Background(), &milvuspb.DummyRequest{
			RequestType: `{"request_type":"query","dbname":"default","collection_name":"secret","output_fields":["count(*)"]}`,
		})

		require.NoError(t, err)
		assert.False(t, queryCalled)
		assert.JSONEq(t, `{"status": "fail"}`, resp.GetResponse())
	})
}

func TestRunAnalyzerCollectionPathRequiresPrivilegeBeforeDispatch(t *testing.T) {
	paramtable.Init()
	Params.Save(Params.CommonCfg.AuthorizationEnabled.Key, "true")
	defer Params.Reset(Params.CommonCfg.AuthorizationEnabled.Key)

	client := &MockMixCoordClientInterface{}
	client.listPolicy = func(ctx context.Context, in *internalpb.ListPolicyRequest) (*internalpb.ListPolicyResponse, error) {
		return &internalpb.ListPolicyResponse{
			Status: merr.Success(),
			UserRoles: []string{
				funcutil.EncodeUserRoleCache("alice", "ordinary"),
			},
		}, nil
	}
	require.NoError(t, InitMetaCache(context.Background(), client))

	node := &Proxy{}
	node.UpdateStateCode(commonpb.StateCode_Healthy)

	resp, err := node.RunAnalyzer(GetContext(context.Background(), "alice:pwd"), &milvuspb.RunAnalyzerRequest{
		Placeholder:    [][]byte{[]byte("hello")},
		DbName:         "default",
		CollectionName: "secret",
		FieldName:      "text",
	})

	require.NoError(t, err)
	assert.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrPrivilegeNotPermitted)
}

func TestTelemetryAdminRPCsRequireRootWhenAuthorizationEnabled(t *testing.T) {
	paramtable.Init()
	Params.Save(Params.CommonCfg.AuthorizationEnabled.Key, "true")
	defer Params.Reset(Params.CommonCfg.AuthorizationEnabled.Key)

	t.Run("GetClientTelemetry", func(t *testing.T) {
		mixCoord := mocks.NewMockMixCoordClient(t)
		mixCoord.EXPECT().GetClientTelemetry(mock.Anything, mock.Anything).Return(&milvuspb.GetClientTelemetryResponse{
			Status: merr.Success(),
		}, nil).Maybe()
		node := &Proxy{mixCoord: mixCoord}
		node.UpdateStateCode(commonpb.StateCode_Healthy)

		resp, err := node.GetClientTelemetry(GetContext(context.Background(), "alice:pwd"), &milvuspb.GetClientTelemetryRequest{})
		require.NoError(t, err)
		assert.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrPrivilegeNotPermitted)
	})

	t.Run("PushClientCommand", func(t *testing.T) {
		mixCoord := mocks.NewMockMixCoordClient(t)
		mixCoord.EXPECT().PushClientCommand(mock.Anything, mock.Anything).Return(&milvuspb.PushClientCommandResponse{
			Status: merr.Success(),
		}, nil).Maybe()
		node := &Proxy{mixCoord: mixCoord}
		node.UpdateStateCode(commonpb.StateCode_Healthy)

		resp, err := node.PushClientCommand(GetContext(context.Background(), "alice:pwd"), &milvuspb.PushClientCommandRequest{})
		require.NoError(t, err)
		assert.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrPrivilegeNotPermitted)
	})

	t.Run("DeleteClientCommand", func(t *testing.T) {
		mixCoord := mocks.NewMockMixCoordClient(t)
		mixCoord.EXPECT().DeleteClientCommand(mock.Anything, mock.Anything).Return(&milvuspb.DeleteClientCommandResponse{
			Status: merr.Success(),
		}, nil).Maybe()
		node := &Proxy{mixCoord: mixCoord}
		node.UpdateStateCode(commonpb.StateCode_Healthy)

		resp, err := node.DeleteClientCommand(GetContext(context.Background(), "alice:pwd"), &milvuspb.DeleteClientCommandRequest{})
		require.NoError(t, err)
		assert.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrPrivilegeNotPermitted)
	})
}
