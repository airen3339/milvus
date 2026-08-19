// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package storagecommon

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestSetStorageIopsConfig(t *testing.T) {
	params := &paramtable.ComponentParam{}
	params.Init(paramtable.NewBaseTable(paramtable.SkipRemote(true), paramtable.SkipEnv(true)))
	require.NoError(t, params.Save(params.CommonCfg.StorageIopsInitialRate.Key, "3000"))
	require.NoError(t, params.Save(params.CommonCfg.StorageIopsMaxRate.Key, "0"))

	config := &indexpb.StorageConfig{}
	SetStorageIopsConfig(config, params)
	require.NotNil(t, config.IopsInitialRate)
	require.NotNil(t, config.IopsMaxRate)
	assert.Equal(t, uint32(3000), config.GetIopsInitialRate())
	assert.Equal(t, uint32(0), config.GetIopsMaxRate())

	assert.NotPanics(t, func() {
		SetStorageIopsConfig(nil, params)
	})
}

func TestGetStorageIopsConfig(t *testing.T) {
	t.Run("missing fields use storage defaults", func(t *testing.T) {
		initialRate, maxRate := GetStorageIopsConfig(&indexpb.StorageConfig{})
		assert.Equal(t, paramtable.DefaultStorageIopsInitialRate, initialRate)
		assert.Equal(t, paramtable.DefaultStorageIopsMaxRate, maxRate)
	})

	t.Run("nil config uses storage defaults", func(t *testing.T) {
		initialRate, maxRate := GetStorageIopsConfig(nil)
		assert.Equal(t, paramtable.DefaultStorageIopsInitialRate, initialRate)
		assert.Equal(t, paramtable.DefaultStorageIopsMaxRate, maxRate)
	})

	t.Run("explicit zero max rate is preserved", func(t *testing.T) {
		initialRateValue := uint32(3000)
		maxRateValue := uint32(0)
		initialRate, maxRate := GetStorageIopsConfig(&indexpb.StorageConfig{
			IopsInitialRate: &initialRateValue,
			IopsMaxRate:     &maxRateValue,
		})
		assert.Equal(t, initialRateValue, initialRate)
		assert.Equal(t, maxRateValue, maxRate)
	})
}
